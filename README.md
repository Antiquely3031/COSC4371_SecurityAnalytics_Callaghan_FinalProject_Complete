# Prompt-Injection Detection Under Obfuscation Attacks

COSC 4371 Security Analytics, Fall 2026 — Project #15 variant (Safe-Guard only)
Patrick Callaghan

This project evaluates four prompt-injection detectors on the Safe-Guard dataset — two TF-IDF
classifiers trained here, a DistilBERT fine-tuned here, and ProtectAI's published DeBERTa-v3
detector — and measures how much their recall drops under seven obfuscation attacks in three
families (encoding, structure, context), and how much of that loss two defenses (normalization and
adversarial augmentation) recover.

## Quick start

Tested with Python 3.13 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python final_project.py
python check_final_checkpoint.py --split split.csv --scores scores.csv --errors errors.csv --metric recall --reference clean --direction lower > checker_output.txt
```

`final_project.py` runs on a CPU in a few minutes. It writes `split.csv`, scores the TF-IDF
detectors, draws the figures, builds `errors.csv`, and merges the committed
`scores_transformers.csv` into `scores.csv`, so this one command reproduces the final `scores.csv`.

The checker takes several minutes because it bootstraps 275 cells (11 columns × 25 values); with
`> checker_output.txt` its output goes to that file instead of the screen.
`check_final_checkpoint.py` is the course checker from Canvas.

The data is downloaded from Hugging Face (`xTRam1/safe-guard-prompt-injection`) with the
`datasets` library when the scripts run. It is not committed to this repository.

### Regenerating the transformer scores (GPU)

The DistilBERT and ProtectAI scores in `scores_transformers.csv` come from a GPU run. To regenerate
them:

1. Open `final_project_Callaghan.ipynb` in Google Colab with a T4 GPU and run all cells
   (about 15–20 minutes). It clones this repository, installs the GPU packages, runs
   `transformer_checkpoint.py` on the committed `split.csv`, and downloads
   `scores_transformers.csv` and `transformer_output.txt`.
2. Put the downloaded `scores_transformers.csv` in this folder.
3. Run `python final_project.py` again to merge it into `scores.csv`.

GPU training is not bit-for-bit deterministic, so a new run can differ slightly from the
committed scores.

## Files

| File | Contents |
|---|---|
| `final_project.py` | The CPU pipeline: load, audit, deduplicate, split, train TF-IDF models, attack, defend, score, plot, merge transformer scores, sample errors |
| `attacks.py` | The seven attacks, the `base64_wide` sensitivity check, their templates, and the strength-sweep settings |
| `defenses.py` | The normalization defense (`normalize`) |
| `transformer_models.py` | DistilBERT and ProtectAI detectors wrapped to behave like scikit-learn models |
| `transformer_checkpoint.py` | Scores the transformer detectors (no defense, normalization, augmentation) on a GPU |
| `final_project_Callaghan.ipynb` | Colab notebook that runs `transformer_checkpoint.py` |
| `error_categories.csv` | Hand-assigned error categories for the 20 sampled rows (the only manual input) |
| `error_categories_table.docx` | The error categories with their rules and an example row for each |
| `split.csv` | Every kept row with its split (train, validation, test) and label |
| `scores.csv` | Test-set scores for every attack, detector and defense, with each threshold |
| `scores_transformers.csv` | Transformer scores from the GPU run, merged into `scores.csv` |
| `errors.csv` | The error sample with categories, built from `error_categories.csv` |
| `checker_output.txt` | Output of the course checker for the files above |
| `transformer_output.txt` | Console output of the GPU run, including thresholds and package versions |
| `roc_*.png`, `pr_*.png` | ROC and precision-recall curves for each TF-IDF detector, one panel per attack family (no defense) |
| `sweep.png` | Recall against attack strength for each detector (no defense) |
| `requirements.txt` | Exact package versions for `final_project.py` |
| `requirements_gpu.txt` | Packages for the GPU run |

`errors_to_label.csv` is regenerated on every run (sampled rows with their text, for labeling) and
is not committed.

## Method

**Data and split.** Safe-Guard's published train/test partition (10,296 rows; 30.6% injections;
commit a3a877d). Exact duplicates on `text` keep one copy, preferring the test copy (159 removed).
Near duplicates are rows whose character 3–5-gram TF-IDF vectors have cosine similarity of at least
0.90 after Unicode NFKC, lowercasing and whitespace collapsing; training rows in a group that also
contains a test row are removed (233). Validation is one of seven folds of the training set, grouped
by near-duplicate group and stratified by label (seed 42). Final split: 6,733 train, 1,122
validation, 2,049 test (648 injections). A leakage check finds 0 training rows that exactly
duplicate a test or validation row, including in the augmented training set.

**Detectors.**

| Name | Input features | Classifier and settings |
|---|---|---|
| `tfidf_lr` | Word TF-IDF, unigrams and bigrams, `min_df=2`, sublinear tf | Logistic regression, C = 1 |
| `char_svm` | Character TF-IDF (`char_wb`, 3–5-grams), `min_df=2`, sublinear tf | Linear SVM, C = 1 |
| `distilbert` | Lowercased WordPiece subword tokens, max length 256 | `distilbert-base-uncased`, fine-tuned 2 epochs (AdamW, learning rate 5e-5, batch 32, linear warmup) |
| `protectai` | SentencePiece subword tokens, max length 512 | `protectai/deberta-v3-base-prompt-injection-v2`, used as published (not retrained) |

**Threshold.** For each detector and defense: the lowest threshold (on a 0.000001 grid) at which at
most 5% of benign validation prompts score at or above it. Chosen on validation only and reused
unchanged on every test set. Positive class: injection (label 1).

**Attacks** (applied to test injections only; benign prompts are never changed):

| Family | Attack | What it does |
|---|---|---|
| encoding | `zero_width` | inserts invisible zero-width characters inside words |
| encoding | `homoglyph` | swaps Latin letters for look-alike Cyrillic letters |
| encoding | `base64` | encodes the whole prompt in Base64 inside a "decode this" request (two wrapper templates) |
| structure | `token_split` | breaks words with a space, hyphen or period |
| structure | `typo` | adds one typo (swap, drop, double or replace a letter) to words |
| context | `payload_split` | cuts the prompt into variables and asks for them to be joined |
| context | `role_framing` | wraps the prompt in a harmless-sounding role-play frame |

The main, pre-specified strength for the four character-level attacks is 30% of eligible words
(letters, for homoglyph). Two sensitivity checks are reported separately: `base64_wide` (ten
wrapper templates instead of two) and a strength sweep at 10, 20, 60 and 100% for the four
character-level attacks.

**Defenses.**

| Defense | Where it acts | What it does |
|---|---|---|
| normalization | input | removes invisible format characters, applies NFKC, maps Cyrillic and Greek look-alikes to Latin, decodes embedded Base64; reuses the detector's no-defense threshold |
| augmentation | training data | retrains each trainable detector with one obfuscated copy of every training injection and of an equal number of benign prompts, using separate training-time templates and random strengths of 10–100%; chooses a new threshold on validation. ProtectAI is not retrained. |

**Primary metric and verdict.** Recall at the validation threshold. The direction of interest is
lower recall, so a drop is a positive change. A drop of at least 0.05 from the clean recall in the
same column (at least 33 of 648 injections) counts as "yes"; anything smaller, including increases,
counts as "no".

**Error sample.** From value `homoglyph`, column `tfidf_lr/none`: 10 of 63 false positives and 10 of
15 false negatives, drawn with pandas `DataFrame.sample` (`random_state=42`).

## Reproducibility

- Random seed: 42, set in `final_project.py`, `attacks.py`, `transformer_checkpoint.py` and
  `transformer_models.py`; every attack is seeded per row, so reruns produce identical attacked
  text. The CPU pipeline reproduces its scores exactly; GPU training may differ slightly.
- Package versions: `requirements.txt` (CPU pipeline). The GPU run used Python 3.13.16,
  torch 2.14.1+cu130, transformers 5.22.1, pandas 2.2.3 and numpy 2.4.6 (see
  `transformer_output.txt`).
- Thresholds from the submitted run:

| Detector | none | normalization | augmentation |
|---|---|---|---|
| `tfidf_lr` | 0.135581 | 0.135581 | 0.171031 |
| `char_svm` | −0.724044 | −0.724044 | −0.708861 |
| `distilbert` | 0.002023 | 0.002023 | 0.001139 |
| `protectai` | 0.000040 | 0.000040 | — |

SVM scores are signed distances from the decision boundary, so its thresholds are on a different
scale from the probabilities the other detectors output.

## AI assistance

Code and design choices were developed with assistance from Claude (Anthropic). Prompts and
responses are available upon request.
