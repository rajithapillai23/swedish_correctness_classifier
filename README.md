# Swedish Grammaticality Scoring

A Swedish grammaticality scoring model developed for a Master's thesis assignment. Given a Swedish text, the model predicts a continuous score between 0 and 1, where higher scores indicate better grammatical correctness.

## Model

The model is based on [KB/bert-base-swedish-cased](https://huggingface.co/KB/bert-base-swedish-cased), fine-tuned for regression.

Architecture:
- Swedish BERT encoder.
- Mean pooling over the final token representations, excluding padding tokens.
- Dropout layer (0.1).
- Linear regression head with sigmoid activation.

The model has fewer than 1.3 billion parameters and is within the assignment's model-size limit.

**Fine-tuned model on Hugging Face:**  
https://huggingface.co/rajitha-pillai/swedish-grammer-bert

## Results

Evaluation using the supplied `evaluate.py` script on the provided 120-example test set:

| Metric | Fine-tuned BERT | Original SVR baseline |
|---|---:|---:|
| Spearman correlation | 0.796 | 0.528 |
| ROC-AUC | 0.941 | 0.783 |
| Prediction time | 15.9 s | 45.8 s |
| Samples per minute | 454 | 157 |

Measurements were made on a laptop with an NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM), AMD Ryzen 7 250 processor and 24 GB RAM.



## Dataset

The initial training data comes from the assignment's starter repository.

The training set contains 478 examples. Each example includes:
- `id`: example identifier.
- `text`: Swedish text.
- `score`: grammaticality score between 0 and 1.
- `label`: good or poor.
- `error`: description of errors, where applicable.
- `group`: identifier linking related original and corrupted examples.

Related examples are kept together during validation using `GroupShuffleSplit`, reducing the risk of data leakage between training and validation.

**Training dataset on Hugging Face:**  
https://huggingface.co/datasets/rajitha-pillai/swedish-grammar-dataset

The local test labels are used for evaluation only and are not included in the public repository.

## Training

Training configuration:

| Parameter | Value |
|---|---:|
| Base model | KB/bert-base-swedish-cased |
| Random seed | 42 |
| Maximum sequence length | 128 |
| Batch size | 8 |
| Gradient accumulation | 2 |
| Effective batch size | 16 |
| Epochs | 5 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Loss function | Mean squared error |
| Dropout | 0.1 |
| Validation split | 20% |
| Validation method | GroupShuffleSplit |

The base model revision is pinned to:

`00d1af0f01320f04124b45e67d09ba3b5f705f89`

The best checkpoint is selected using validation Spearman correlation.

## Repository structure

```text
swedish_correctness_classifier/
├── data/
│   ├── train.jsonl
│   └── test.jsonl
├── train_bert.py
├── predict.py
├── predict_svr.py
├── analyse_dataset.py
├── requirements.txt
├── evaluate.py
└── README.md
```

The trained model is hosted separately on Hugging Face.

## Installation

Python 3.11 is recommended.

Clone the repository:

```bash
git clone https://github.com/rajithapillai23/swedish_correctness_classifier.git
cd swedish_correctness_classifier
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch is installed separately because the appropriate version depends on the available hardware.

The training and GPU prediction environment used PyTorch 2.11.0 with CUDA 13.0:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

For CPU-only installations, install the appropriate CPU build of PyTorch instead.

## Reproducing training

Make sure `data/train.jsonl` is available, then run:

```bash
python train_bert.py
```

The script downloads the pinned base model revision, creates a group-aware training and validation split, fine-tunes the model and saves the best checkpoint in `bert_model/`.

The training script sets random seeds for Python, NumPy and PyTorch and configures deterministic operations where supported.

## Running predictions

The required prediction interface is:

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

The prediction script downloads the fine-tuned model from Hugging Face when needed.

Input format (`test.jsonl`):

```json
{"id": 1, "text": "Det här är en korrekt svensk mening."}
{"id": 2, "text": "Det här mening är grammatiskt fel."}
```

Output format (`scores.jsonl`):

```json
{"id": 1, "score": 0.95}
{"id": 2, "score": 0.32}
```

Each output score is a floating-point number between 0 and 1, and each input ID is preserved.

## Evaluation

The supplied evaluation script can be used to evaluate the prediction interface:

```bash
python evaluate.py
```

It measures Spearman correlation, ROC-AUC, total prediction time and samples per minute using the supplied evaluation data.

## Limitations

The training dataset is relatively small and contains a limited range of Swedish grammatical errors. The model may not generalize equally well to all text domains, dialects, informal writing or complex grammatical constructions.

The model predicts grammaticality scores based on patterns learned from the training examples. Its scores should not be interpreted as definitive linguistic judgments.