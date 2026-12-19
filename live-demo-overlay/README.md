# Fake News Detection Using NLP

**Live demo:** https://arnav-singh-20.github.io/Fake-news-detection/ (runs fully in your browser: the INT8 ONNX model is downloaded once, about 67 MB, and your text never leaves your device).

An end-to-end NLP pipeline that classifies news articles as **FAKE** or **REAL**. It covers data cleaning with leakage removal, TF-IDF baselines, DistilBERT fine-tuning, an out-of-domain evaluation, word-level explanations, and a FastAPI web app.

Most fake-news projects report 98–99% accuracy and stop there. This one also measures **where that accuracy comes from** and **whether it carries over to text the model has never seen**. Those two results are the most valuable part of the report.

**New to the code?** Read `docs/Code_Walkthrough.pdf`: every file explained block by block and line by line, plus the concepts behind it and viva questions.

---

## Quick start (about 5 minutes on a laptop)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.prepare                # downloads McIntire + LIAR, cleans, de-duplicates, splits
python -m src.train_baselines        # LR / SVM / NB + leakage audit (~1 min)
python -m src.explain                # top-feature chart + error analysis
python -m src.report                 # reports/results_mcintire.md + comparison chart

uvicorn app.main:app --reload        # open http://127.0.0.1:8000
```

A trained baseline model is already included in `models/baseline_logreg.joblib`, so the web app runs immediately after `pip install`.

**Transformer (needs a GPU):** open `notebooks/train_transformer_colab.ipynb` in Google Colab, select the T4 GPU runtime, upload this zip, and run all cells. Download `transformer_model.zip`, unzip it so that `models/transformer/` exists, and the web app switches to DistilBERT automatically.

```bash
python -m pytest -q                  # 9 tests: cleaning rules + API
```

---

## Datasets

| Dataset | Role | How to get it |
|---|---|---|
| **McIntire fake_or_real_news** (6,335 articles, 2015–16 US politics) | Default train/val/test | Downloaded automatically |
| **LIAR** (12.8K PolitiFact claims; 10,158 after binarising) | **Out-of-domain test only**, never trained on | Downloaded automatically |
| **WELFake** (72K articles) | Recommended larger training set | Kaggle → `WELFake_Dataset.csv` → `python -m src.prepare --dataset welfake --path WELFake_Dataset.csv` |
| **ISOT** (45K articles) | Alternative | Kaggle/UVic → folder with `Fake.csv`, `True.csv` → `python -m src.prepare --dataset isot --path <folder>` |

After preparing WELFake or ISOT, pass `--dataset welfake` (or `isot`) to every later command.

- **Labels:** `1 = FAKE`, `0 = REAL` everywhere.
- **LIAR binarisation:** `pants-fire`, `false` and `barely-true` count as FAKE. `mostly-true` and `true` count as REAL. `half-true` is dropped because it is ambiguous.
- **WELFake label check:** the dataset card and the actual file have been reported to disagree on which value means fake. The loader infers it from which class mentions "Reuters" (wire copy is real news) and prints what it decided. Override with `--fake-label 0` or `--fake-label 1`.

---

## Workflow

```
raw data ─► clean + remove leakage ─► de-duplicate ─► stratified split ─► models ─► evaluation ─► explain ─► web app
            (src/clean.py)            (exact+MinHash)  80/10/10 + LIAR OOD
```

1. **Cleaning** (`src/clean.py`). Each article is title + body with unicode normalised. The cleaner then removes **source signatures** that leak the label:
   - Reuters datelines such as `WASHINGTON (Reuters) -`
   - social share bars (`Google Pinterest Digg Linkedin…`)
   - `Featured image via…`, photo credits, author email footers, "Reprinted from…" notes
   - embedded tweets, URLs and @handles
2. **De-duplication.** Exact duplicates are removed first; if the same text appears with both labels, every copy is dropped. Near-duplicates are then removed with MinHash-LSH (word 5-gram shingles, Jaccard ≥ 0.9). This happens **before** splitting, so no article or near-copy appears in both train and test.
3. **Splits.** Stratified 80/10/10 with seed 42. Hyper-parameters are chosen on validation only, the test set is used once, and the LIAR set is never seen during training.
4. **Baselines** (`src/train_baselines.py`). TF-IDF word 1–2 grams (`sublinear_tf`, up to 200K features) with Logistic Regression, Linear SVM and Complement Naive Bayes. Add `--char` for character 3–5 grams.
5. **Leakage audit**, with four extra Logistic Regression runs:
   - raw text vs cleaned text
   - a model that sees only the **first 100 characters**
   - cleaned text with **dates masked**
   - the out-of-domain LIAR test
6. **Transformer** (`src/train_transformer.py`). A plain PyTorch loop fine-tunes `distilbert-base-uncased` with AdamW, linear warm-up and decay, gradient clipping, mixed precision on GPU, and early stopping on validation macro-F1. Any Hugging Face model works through `--model`, for example `roberta-base`.
7. **Evaluation** (`src/metrics.py`). Accuracy, macro-F1, precision/recall/F1 per class, ROC-AUC and confusion matrices, reported for both the test set and the out-of-domain set.
8. **Explainability** (`src/predictor.py`, `src/explain.py`).
   - Global: the strongest Logistic Regression coefficients.
   - Local: **word occlusion**. Each word is deleted, the text is re-scored, and the change in P(fake) is recorded. This works the same way for TF-IDF and transformer models.
   - `explain.py` also lists the model's **most confident mistakes**, which you can use for the error-analysis section.
9. **Web app** (`app/`). FastAPI backend with a single-page frontend. It shows the verdict, a probability meter, the words that drove the score, and highlighted text. It warns on short inputs and on 40–60% predictions.

---

## Results (McIntire, measured; produced by the commands above)

4,977 train / 622 val / 623 test articles after cleaning and de-duplication (6,335 loaded; 113 removed as short, duplicate or near-duplicate).

| Model | Test acc | Test macro-F1 | Test ROC-AUC | OOD (LIAR) acc | OOD macro-F1 | OOD ROC-AUC |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 93.4 | 93.4 | 98.6 | 54.3 | 43.1 | 51.0 |
| TF-IDF + Linear SVM | **94.1** | **94.1** | 98.8 | 53.9 | 44.1 | 50.9 |
| TF-IDF + Complement NB | 92.3 | 92.3 | 97.7 | 48.6 | 46.3 | 52.0 |
| Fine-tuned DistilBERT | *run the Colab notebook* | | | | | |

Majority-class reference: test 50.7%, OOD 55.5%. With `--char` added, Linear SVM reaches 94.5% test accuracy, but training takes about 6 times longer.

**Leakage audit (Logistic Regression):**

| Setting | Test acc | OOD acc |
|---|---|---|
| Cleaned text (main) | 93.4 | 54.3 |
| Raw text, no cleaning | 93.6 | 54.3 |
| Only first 100 characters (raw) | 86.5 | 47.9 |
| Only first 100 characters (cleaned) | 86.2 | 48.0 |
| Cleaned + dates masked | 93.6 | 54.6 |

### What the numbers say

1. **The in-domain score is high but does not generalise.** About 93–94% on held-out McIntire articles drops to an out-of-domain ROC-AUC of about 0.51, which is chance. The models learned what *these particular websites in 2016* look like, not a general notion of "fake".
2. **The opening line alone gives 86%.** That much accuracy from 100 characters means the label is largely predictable from source style and topic. McIntire labels are assigned per website, not per article, so the model learns "which kind of site wrote this".
3. **Top features are topical and temporal, not stylistic.** Fake-side features: `2016`, `october`, `november`, `hillary`, `wikileaks`, `share`. Real-side features: `said`, `gop`, `cruz`, `fox news`, `monday`. Most of the fake articles in McIntire were scraped around the 2016 election. Character n-grams also pick up punctuation habits of the source sites, such as `--` versus `—`.
4. **Cleaning barely changed McIntire** (93.6 → 93.4): it contains few Reuters datelines. Run the same audit on **ISOT or WELFake** and the raw-vs-cleaned gap is the main finding to report, because their real articles are mostly Reuters wire copy.
5. **The LIAR comparison is deliberately harsh.** It tests one-sentence claims against a model trained on full articles. A fair second OOD test is to train on WELFake and test on McIntire (or the reverse).

These results are the basis of a strong discussion section: the high in-domain score, the reasons it is inflated, and the evidence that the model cannot fact-check.

10. **Fast inference with ONNX Runtime** (`src/export_onnx.py`, `src/benchmark.py`). The fine-tuned model is exported to ONNX with dynamic batch and sequence axes and optionally quantized to INT8. The export checks that the ONNX output matches PyTorch. `OnnxPredictor` then serves it without PyTorch. This also speeds up the word-occlusion explanations, because they re-score the article about 150 times per request.

```bash
python -m src.export_onnx                    # models/transformer -> models/onnx (model.onnx + model.int8.onnx)
python -m src.benchmark                      # PyTorch vs ONNX FP32 vs ONNX INT8 vs TF-IDF (plus PyTorch on GPU if there is one)
MODEL_KIND=onnx uvicorn app.main:app         # serve with ONNX Runtime (ONNX_VARIANT=fp32|int8)
```

The benchmark reports p50/p95 latency at batch sizes 1, 8 and 32, throughput, file size, memory, `/api/predict` time with explanations, and test accuracy and macro-F1, so any quality cost of quantization is visible. Each backend runs in its own process. Results go to `reports/benchmark_mcintire.md`. CUDA and TensorRT are used automatically when `onnxruntime-gpu` and the matching libraries are installed.

---

## Project structure

```
fake-news-detection/
├── src/
│   ├── data.py               dataset download + loaders (McIntire, LIAR, WELFake, ISOT)
│   ├── clean.py              leakage removal, normalisation, MinHash de-dup, date masking
│   ├── prepare.py            step 1: build train/val/test + OOD splits
│   ├── train_baselines.py    step 2: TF-IDF models + leakage audit
│   ├── train_transformer.py  step 3: DistilBERT / RoBERTa fine-tuning
│   ├── explain.py            step 4: feature chart + confident-error analysis
│   ├── report.py             step 5: results table + comparison chart
│   ├── export_onnx.py        step 6: ONNX export, INT8 quantization, parity check vs PyTorch
│   ├── benchmark.py          step 7: latency / throughput / size / memory / quality per backend
│   ├── metrics.py            shared metrics + confusion-matrix plots
│   └── predictor.py          inference + word-occlusion explanations (baseline, transformer & ONNX)
├── app/                      FastAPI backend + static frontend
├── tools/make_dummy_model.py untrained DistilBERT-shaped model for tests and offline latency checks
├── notebooks/train_transformer_colab.ipynb
├── models/baseline_logreg.joblib    trained TF-IDF + LR (McIntire)
├── reports/                  results_mcintire.md, metrics JSON, figures
├── tests/                    pytest suite
├── docs/Code_Walkthrough.pdf line-by-line explanation of every file
└── requirements.txt
```

## API

```
POST /api/predict   {"text": "...", "explain": true}
→ {"label": "FAKE", "p_fake": 0.9962, "confidence": 0.9962, "n_words": 103,
   "warnings": [], "explanation": [{"word": "share", "impact": 0.0024, "direction": "fake"}, ...]}
GET  /api/info      model name, training set, test + OOD metrics
GET  /api/health
```

Set `MODEL_KIND=baseline`, `transformer` or `onnx` to force a model. The default `auto` uses ONNX if `models/onnx/` exists, then the PyTorch transformer if `models/transformer/` exists, then the baseline.

## Limitations

- **Style, not truth.** The model judges how closely the writing resembles its training data and never checks a claim against evidence. A well-written false article can be scored REAL.
- **Labels are site-level.** Every article from a "fake" site is labelled fake, including opinion pieces that contain no false claims, so the labels themselves are noisy.
- **Time-bound.** The training data covers US politics in 2015–17, so performance on Indian news or current events will be much lower.
- **Truncated input.** The transformer reads only the first 256 tokens of each article.

## Possible extensions

- Cross-dataset training and testing (WELFake → McIntire).
- Adding LIAR metadata (speaker, party, credit history) as features.
- Claim retrieval against a fact-check database.
- Multilingual models (`xlm-roberta-base`) for Hindi news.
- Probability calibration (reliability diagram).
