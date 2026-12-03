import json
import random
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, set_seed
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
MODEL_NAME = "KB/bert-base-swedish-cased"
MODEL_REVISION = "00d1af0f01320f04124b45e67d09ba3b5f705f89"

DATA_PATH = "data/train.jsonl"
OUTPUT_DIR = Path("bert_model")

MAX_LENGTH = 128
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 2
EPOCHS = 5
LEARNING_RATE = 2e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    torch.use_deterministic_algorithms(True)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# Load and split dataset
# --------------------------------------------------

with open(DATA_PATH, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

texts = [r["text"] for r in rows]
scores = np.array([r["score"] for r in rows], dtype=np.float32)
groups = np.array([r["group"] for r in rows])
labels = [r["label"] for r in rows]

# Keep related examples together.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(texts, scores, groups)
)

print("Training examples:", len(train_idx))
print("Validation examples:", len(val_idx))


# --------------------------------------------------
# Tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION
)


class SwedishDataset(Dataset):

    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = self.indices[item]

        return {
            "text": texts[idx],
            "score": scores[idx]
        }


def collate_fn(batch):
    batch_texts = [x["text"] for x in batch]

    encoded = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded["scores"] = torch.tensor(
        [x["score"] for x in batch],
        dtype=torch.float32
    )

    return encoded


train_loader = DataLoader(
    SwedishDataset(train_idx),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    SwedishDataset(val_idx),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)


# --------------------------------------------------
# Model
# --------------------------------------------------

class GrammaticalityModel(nn.Module):

    def __init__(self, model_name):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
             revision=MODEL_REVISION
        )

        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(0.1)
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = output.last_hidden_state

        mask = attention_mask.unsqueeze(-1).float()

        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        score = self.regressor(self.dropout(pooled)).squeeze(-1)

        # Keep predicted grammaticality scores between 0 and 1.
        return torch.sigmoid(score)


model = GrammaticalityModel(MODEL_NAME).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.MSELoss()

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate():

    model.eval()

    predictions = []
    actual_scores = []

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):
                output = model(input_ids, attention_mask)

            predictions.extend(output.float().cpu().numpy())
            actual_scores.extend(batch["scores"].numpy())

    predictions = np.array(predictions)
    actual_scores = np.array(actual_scores)

    correlation = spearmanr(
        actual_scores,
        predictions
    ).statistic

    val_labels = [
        1 if labels[i] == "good" else 0
        for i in val_idx
    ]

    auc = roc_auc_score(val_labels, predictions)

    return correlation, auc


# --------------------------------------------------
# Training
# --------------------------------------------------

best_spearman = -float("inf")
best_state = None

for epoch in range(EPOCHS):

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0

    for step, batch in enumerate(train_loader):

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        targets = batch["scores"].to(DEVICE)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):
            predictions = model(input_ids, attention_mask)
            loss = loss_function(predictions, targets)
            

        group_start = (
            step // GRADIENT_ACCUMULATION
        ) * GRADIENT_ACCUMULATION

        group_size = min(
            GRADIENT_ACCUMULATION,
            len(train_loader) - group_start
        )

        scaler.scale(loss / group_size).backward()

        total_loss += loss.item()

        if (
            (step + 1) % GRADIENT_ACCUMULATION == 0
            or (step + 1) == len(train_loader)
        ):
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    avg_loss = total_loss / len(train_loader)

    val_spearman, val_auc = evaluate()

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {avg_loss:.4f} | "
        f"Spearman: {val_spearman:.4f} | "
        f"ROC-AUC: {val_auc:.4f}"
    )

    if np.isfinite(val_spearman) and val_spearman > best_spearman:
        best_spearman = val_spearman
        best_state = copy.deepcopy(model.state_dict())


# --------------------------------------------------
# Save best model
# --------------------------------------------------

if best_state is None:
    raise RuntimeError("Training failed: no valid model checkpoint.")

model.load_state_dict(best_state)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.save(
    model.state_dict(),
    OUTPUT_DIR / "model.pt"
)

tokenizer.save_pretrained(OUTPUT_DIR)

with open(OUTPUT_DIR / "config.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "model_name": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "gradient_accumulation": GRADIENT_ACCUMULATION,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "validation_split": 0.2,
            "validation_strategy": "GroupShuffleSplit",
            "dropout": 0.1,
            "best_validation_spearman": float(best_spearman),
            "training_examples": len(train_idx),
            "validation_examples": len(val_idx),
            "optimizer": "AdamW",
            "loss_function": "MSELoss",
            "device_used": str(DEVICE),
            "mixed_precision": USE_AMP
        },
        f,
        indent=2
    )

print("\nTraining complete.")
print("Best validation Spearman:", best_spearman)
print("Model saved to:", OUTPUT_DIR)
