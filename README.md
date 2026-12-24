# Applied AI Projects | Güncel Yapay Zeka Uygulamaları

![CI](https://github.com/EsraHatipoglu/applied-ai-projects/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A production-structured, reproducible Python ML benchmark suite comparing **9 models** across **2 multi-class classification** tasks (`Iris`, `Wine`) and **1 regression** task (`Diabetes`). Features leak-free `scikit-learn` `Pipeline` wrappers, 5-fold cross-validation, CLI runner, automated diagnostic plots, model persistence (`.joblib`), unit/integration tests, and GitHub Actions CI.

*`Iris`, `Wine` ve `Diabetes` veri kümeleri üzerinde **9 modeli** karşılaştıran; veri sızıntısından arındırılmış `Pipeline` mimarisine, 5 katlı çapraz doğrulamaya, CLI arayüzüne, otomatik grafik üretimine, testlere ve GitHub Actions CI entegrasyonuna sahip uçtan uca makine öğrenmesi projesi.*

---

## Project Architecture

```text
applied-ai-projects/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.11 & 3.12)
├── pyproject.toml                  # Packaging & `applied-ai` CLI entry point
├── requirements.txt
├── LICENSE                         # MIT License
├── src/applied_ai/
│   ├── datasets.py                 # Loads Iris, Wine, Diabetes (or local CSV overrides)
│   ├── modeling.py                 # Leak-free Pipeline & model registry
│   ├── evaluation.py               # Hold-out test + 5-fold CV evaluation
│   ├── visualization.py            # Comparison, confusion matrix & residual plots
│   └── cli.py                      # Command-line runner (`--task`, `--save-models`, ...)
├── tests/test_pipeline.py          # 7 unit & integration tests
└── reports/
    ├── metrics.json                # Machine-readable benchmark output
    ├── metrics_summary.csv         # Tabular summary across all 9 models
    └── figures/                    # Auto-generated diagnostic PNGs
```

---

## Quick Start

```bash
git clone https://github.com/EsraHatipoglu/applied-ai-projects.git
cd applied-ai-projects
pip install -e ".[dev]"

# Run all 3 benchmarks, export metrics & generate plots
applied-ai --task all --save-models

# Or run a single task via module invocation
PYTHONPATH=src python -m applied_ai --task iris

# Run unit & integration tests
pytest -v
```

> Works out of the box with zero manual dataset downloads — `datasets.py` automatically loads the canonical `scikit-learn` datasets (while optionally supporting local CSV overrides via `--data-dir`).

---

## Benchmark Results (Hold-Out 80/20 + 5-Fold CV)

### 1. Iris Species Classification (`150 × 5`, 3 classes)

| Model | Test Accuracy | Test Macro-F1 | 5-Fold CV Macro-F1 |
| :--- | :---: | :---: | :---: |
| **SVC (RBF)** | **0.9667** | **0.9666** | **0.9665 ± 0.0167** |
| Logistic Regression | 0.9333 | 0.9333 | 0.9580 ± 0.0268 |
| KNN (`k=5`) | 0.9333 | 0.9327 | 0.9580 ± 0.0268 |

| Model Comparison | Confusion Matrix (SVC) |
| :---: | :---: |
| ![Iris Comparison](reports/figures/iris_comparison.png) | ![Iris Confusion Matrix](reports/figures/iris_confusion_matrix.png) |

### 2. Wine Cultivar Classification (`178 × 14`, 3 classes)

| Model | Test Accuracy | Test Macro-F1 | 5-Fold CV Macro-F1 |
| :--- | :---: | :---: | :---: |
| **KNN (`k=5`)** | **0.9722** | **0.9718** | 0.9512 ± 0.0365 |
| Logistic Regression | 0.9722 | 0.9710 | 0.9796 ± 0.0273 |
| **SVC (RBF)** | **0.9722** | 0.9710 | **0.9865 ± 0.0167** |

| Model Comparison | Confusion Matrix (KNN) |
| :---: | :---: |
| ![Wine Comparison](reports/figures/wine_comparison.png) | ![Wine Confusion Matrix](reports/figures/wine_confusion_matrix.png) |

### 3. Diabetes Progression Regression (`442 × 11`, continuous)

| Model | Test MAE | Test RMSE | Test R² | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge (`alpha=1.0`)** | 42.8120 | **53.7775** | **0.4541** | **0.4808 ± 0.0404** |
| Linear Regression | **42.7941** | 53.8534 | 0.4526 | 0.4804 ± 0.0409 |
| Random Forest Regressor | 44.1712 | 54.3984 | 0.4415 | 0.3983 ± 0.0719 |

| Model Comparison | Diagnostics (Ridge) |
| :---: | :---: |
| ![Diabetes Comparison](reports/figures/diabetes_comparison.png) | ![Diabetes Residuals](reports/figures/diabetes_residuals.png) |

---

## Türkçe Özet

Bu proje, klasik bir ders ödevinden tam donanımlı ve yeniden üretilebilir bir Python makine öğrenmesi paketine dönüştürülmüştür:

- **Sıfır kurulum maliyeti:** `Iris`, `Wine` ve `Diabetes` veri kümeleri doğrudan `scikit-learn` üzerinden yüklenir; isteğe bağlı `--data-dir` ile yerel CSV desteği sunar.
- **Veri sızıntısı önleme:** `StandardScaler` her modelde `Pipeline` içinde kapsüllenerek hem %80/%20 test ayrımında hem 5 katlı çapraz doğrulamada yalnızca eğitim katlarına `fit` edilir.
- **CLI & Test & CI:** Komut satırı arayüzü (`applied-ai --task all --save-models`), 7 otomatik test ve Python 3.11/3.12 GitHub Actions iş akışı içerir.
- **Öne çıkan bulgular:**
  - **Iris:** RBF çekirdekli SVC hem testte (`0.9667` Accuracy) hem 5 katlı CV'de (`0.9665` Macro-F1) lider.
  - **Şarap:** Tüm modeller testte 36 örneğin 35'ini doğru sınıflandırdı (`0.9722`); CV'de en kararlı model SVC (`0.9865`).
  - **Diyabet:** Doğrusal ilişki ve çoklu doğrusal bağlantı nedeniyle L2 düzenlileştirmeli `Ridge` (`R² = 0.4541`, CV `0.4808`) ağaç topluluğunu geride bıraktı.

---

## Author

**Esra Hatipoğlu** — [GitHub](https://github.com/EsraHatipoglu) · Licensed under [MIT](LICENSE)
