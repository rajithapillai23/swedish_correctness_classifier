
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import snapshot_download

MODEL_ID = "rajitha-pillai/swedish-grammer-bert"

MODEL_DIR = Path(
    snapshot_download(
        repo_id=MODEL_ID,
        repo_type="model",
        local_dir=Path(__file__).parent / "downloaded_model"
    )
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GrammaticalityModel(nn.Module):
    def __init__(self, encoder_dir):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_dir)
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
        return torch.sigmoid(
            self.regressor(self.dropout(pooled)).squeeze(-1)
        )


def main():
    parser = argparse.ArgumentParser(
        description="Score Swedish grammatical correctness from 0 to 1."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(MODEL_DIR / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    model = GrammaticalityModel(MODEL_DIR / "encoder")
    head = torch.load(
    MODEL_DIR / "regression_head.pt",
    map_location="cpu",
    weights_only=True
    )
    model.regressor.load_state_dict(head)
    model.to(DEVICE)
    model.eval()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    with open(args.output, "w", encoding="utf-8") as f:
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            texts = [row["text"] for row in batch]

            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=config["max_length"],
                return_tensors="pt"
            )
            encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

            with torch.no_grad():
                scores = model(
                    encoded["input_ids"],
                    encoded["attention_mask"]
                )

            for row, score in zip(batch, scores.cpu().tolist()):
                result = {
                    "id": row["id"],
                    "score": float(np.clip(score, 0.0, 1.0))
                }
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Predictions saved: {len(rows)}")
    print(f"Device: {DEVICE}")


if __name__ == "__main__":
    main()
