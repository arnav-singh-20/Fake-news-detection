# Results: mcintire

Data after cleaning and de-duplication: 4977 train / 622 val / 623 test articles (loaded 6335). Out-of-domain set: 10158 LIAR claims.

## Model comparison (%)

| Model | Test acc | Test macro-F1 | Test ROC-AUC | OOD acc | OOD macro-F1 | OOD ROC-AUC |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 93.4 | 93.4 | 98.6 | 54.3 | 43.2 | 51.0 |
| TF-IDF + Linear SVM | 94.1 | 94.1 | 98.8 | 53.9 | 44.2 | 50.9 |
| TF-IDF + Complement NB | 92.1 | 92.1 | 97.9 | 49.0 | 47.2 | 52.0 |

Majority-class reference: test 50.7%, OOD 55.5%.

## Leakage audit: Logistic Regression (%)

| Setting | Test acc | Test macro-F1 | OOD acc |
|---|---|---|---|
| Cleaned text (main model) | 93.4 | 93.4 | 54.3 |
| raw (no cleaning) | 93.7 | 93.7 | 54.1 |
| probe raw[:100] | 86.5 | 86.5 | 47.9 |
| probe cleaned[:100] | 86.2 | 86.2 | 48.0 |
| cleaned + dates masked | 93.7 | 93.7 | 54.6 |

- **raw vs cleaned**: the gap is the accuracy that came from source signatures (datelines, share bars, URLs).
- **probe [:100]**: a model that sees only the first 100 characters. Accuracy far above 50% means the label is predictable from the opening line alone (source style, topic, period).
- **dates masked**: dates, years and weekdays replaced by a placeholder, to test whether the model relies on *when* articles were collected.

## Strongest features (Logistic Regression, cleaned text)

- Fake: `2016`, `october`, `hillary`, `november`, `article`, `election`, `november 2016`, `share`, `the us`, `wikileaks`, `us`, `source`, `the election`, `russia`, `oct`, `your`, `email`, `by`, `print`, `podesta`
- Real: `said`, `gop`, `obama`, `cruz`, `he said`, `sanders`, `candidates`, `conservative`, `fox news`, `fox`, `republicans`, `president`, `but`, `monday`, `state`, `sen`, `republican`, `the islamic`, `islamic state`, `tuesday`

![Model comparison](figures/mcintire/model_comparison.png)
