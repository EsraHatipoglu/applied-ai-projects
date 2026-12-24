# Applied AI Projects | Güncel Yapay Zeka Uygulamaları

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)

> End-to-end comparative machine learning experiments across **2 multi-class classification** and **1 regression** dataset (9 models total), using stratified splitting and train-only feature scaling to prevent data leakage.
>
> *Katmanlı veri ayrımı ve yalnızca eğitim verisi üzerinde öğrenilen ölçekleme ile **2 çok sınıflı sınıflandırma** ve **1 regresyon** problemi üzerinde uçtan uca karşılaştırmalı makine öğrenmesi çalışmaları (toplam 9 model).*

---

## English

### Overview

This repository evaluates three machine learning algorithms per dataset across two multi-class classification tasks and one regression task (9 trained models in total):

| Dataset | Shape | Target | Task | Missing Values |
| :--- | :---: | :---: | :---: | :---: |
| `G01_Iris_Cicekleri.csv` | 150 × 5 | `species` | Classification (3 classes) | 0 |
| `G02_Kimyasal_Olcumler.csv` | 178 × 14 | `wine_class` | Classification (3 classes) | 0 |
| `G03_Diyabet_Ilerleme_Verisi.csv` | 442 × 11 | `progression_score` | Regression (continuous) | 0 |

### Methodology

- **Data Exploration:** Confirmed zero missing (`NaN`) values across all three datasets and separated features (`X`) from target variables (`y`).
- **Train / Test Split:** 80% / 20% split with `random_state=42` (`stratify=y` applied for both classification datasets).
- **Feature Scaling:** `StandardScaler` is fit exclusively on the training set (`fit_transform`) and applied to the test set (`transform`) to prevent data leakage.
- **Evaluation Metrics:** `Accuracy` & `Macro-F1` for classification; `MAE` & `R²` for regression.

### Results

#### 1. Iris Species (`G01_Iris_Cicekleri.csv`) — *Multi-Class Classification*

*4 morphological features · 30 test samples*

| Model | Key Parameters | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: |
| **SVC** | RBF kernel, `random_state=42` | **0.9667** | **0.9666** |
| Logistic Regression | `max_iter=1000` | 0.9333 | 0.9333 |
| KNN | `n_neighbors=5` | 0.9333 | 0.9327 |

*Takeaway:* SVC with an RBF kernel achieved the highest accuracy (96.67%) by capturing the nonlinear decision boundary between the two partially overlapping classes.

#### 2. Wine Chemical Measurements (`G02_Kimyasal_Olcumler.csv`) — *Multi-Class Classification*

*13 chemical features · 36 test samples*

| Model | Key Parameters | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: |
| **KNN** | `n_neighbors=5` | **0.9722** | **0.9718** |
| Logistic Regression | `max_iter=1000` | 0.9722 | 0.9710 |
| SVC | RBF kernel, `random_state=42` | 0.9722 | 0.9710 |

*Takeaway:* All three models correctly classified 35 out of 36 test samples (97.22%), demonstrating the strong impact of `StandardScaler` on distance- and margin-based algorithms when features span different units.

#### 3. Diabetes Progression (`G03_Diyabet_Ilerleme_Verisi.csv`) — *Regression*

*10 clinical & serum features · 89 test samples*

| Model | Key Parameters | MAE | R² |
| :--- | :--- | :---: | :---: |
| **Ridge Regression** | `alpha=1.0` | 42.8120 | **0.4541** |
| **Linear Regression** | Ordinary Least Squares | **42.7941** | 0.4526 |
| Random Forest Regressor | `n_estimators=100, random_state=42` | 44.1701 | 0.4415 |

*Takeaway:* Regularized and ordinary linear models outperformed Random Forest because the underlying feature-target relationship is largely linear with multicollinearity among clinical predictors.

### Summary Table

| Dataset | Best Model | Best Score |
| :--- | :--- | :--- |
| Iris (`G01`) | SVC (RBF) | Accuracy: `0.9667` / Macro-F1: `0.9666` |
| Wine (`G02`) | KNN (`k=5`) | Accuracy: `0.9722` / Macro-F1: `0.9718` |
| Diabetes (`G03`) | Ridge / Linear Regression | MAE: `42.7941` / R²: `0.4541` |

### How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the dataset CSV files in the project root directory:
   - `G01_Iris_Cicekleri.csv`
   - `G02_Kimyasal_Olcumler.csv`
   - `G03_Diyabet_Ilerleme_Verisi.csv`
   > **Note:** Course dataset CSV files are not included in this repository.
3. Run the script:
   ```bash
   python odevi_calistir.py
   ```

---

## Türkçe

### Genel Bakış

Bu depo, iki çok sınıflı sınıflandırma ve bir regresyon problemi üzerinde toplam dokuz farklı makine öğrenmesi modelinin karşılaştırmalı performans analizini içermektedir:

| Veri Kümesi | Boyut | Hedef Sütun | Problem Türü | Eksik Değer |
| :--- | :---: | :---: | :---: | :---: |
| `G01_Iris_Cicekleri.csv` | 150 × 5 | `species` | Sınıflandırma (3 sınıf) | 0 |
| `G02_Kimyasal_Olcumler.csv` | 178 × 14 | `wine_class` | Sınıflandırma (3 sınıf) | 0 |
| `G03_Diyabet_Ilerleme_Verisi.csv` | 442 × 11 | `progression_score` | Regresyon (Sürekli) | 0 |

### Yöntem ve Değerlendirme Protokolü

- **Veri Keşfi:** Üç veri kümesinde de eksik (`NaN`) değer bulunmadığı doğrulanmış, öznitelikler (`X`) ve hedef (`y`) ayrıştırılmıştır.
- **Eğitim / Test Ayrımı:** Tekrarlanabilirlik için `random_state=42` ile %80 eğitim / %20 test ayrımı; sınıflandırmada sınıf dengesini korumak için `stratify=y` uygulanmıştır.
- **Öznitelik Ölçekleme:** Veri sızıntısını (data leakage) önlemek için `StandardScaler` yalnızca eğitim verisine `fit_transform()`, test verisine ise `transform()` ile uygulanmıştır.
- **Başarı Metrikleri:** Sınıflandırmada `Accuracy` ve `Macro-F1`; regresyonda `MAE` ve `R²`.

### Sonuçlar ve Değerlendirme

#### 1. Iris Çiçek Türleri (`G01_Iris_Cicekleri.csv`)

| Algoritma | Temel Parametreler | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: |
| **SVC** | RBF çekirdeği, `random_state=42` | **0.9667** | **0.9666** |
| Logistic Regression | `max_iter=1000` | 0.9333 | 0.9333 |
| KNN | `n_neighbors=5` | 0.9333 | 0.9327 |

*Yorum:* Kısmen örtüşen sınıflar arasında doğrusal olmayan karar sınırı oluşturabilen RBF çekirdekli SVC, %96.67 doğrulukla en yüksek başarıyı elde etmiştir.

#### 2. Şarap Kimyasal Ölçümleri (`G02_Kimyasal_Olcumler.csv`)

| Algoritma | Temel Parametreler | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: |
| **KNN** | `n_neighbors=5` | **0.9722** | **0.9718** |
| Logistic Regression | `max_iter=1000` | 0.9722 | 0.9710 |
| SVC | RBF çekirdeği, `random_state=42` | 0.9722 | 0.9710 |

*Yorum:* Üç algoritma da 36 test örneğinden 35'ini doğru tahmin etmiştir (%97.22). Farklı birimlerdeki 13 kimyasal özniteliğin `StandardScaler` ile ölçeklenmesi yüksek kararlılık sağlamıştır.

#### 3. Diyabet İlerleme Skoru (`G03_Diyabet_Ilerleme_Verisi.csv`)

| Algoritma | Temel Parametreler | MAE | R² |
| :--- | :--- | :---: | :---: |
| **Ridge Regression** | `alpha=1.0` | 42.8120 | **0.4541** |
| **Linear Regression** | Varsayılan en küçük kareler | **42.7941** | 0.4526 |
| Random Forest Regressor | `n_estimators=100, random_state=42` | 44.1701 | 0.4415 |

*Yorum:* Klinik göstergeler ile ilerleme skoru arasındaki ilişkinin büyük ölçüde doğrusal olması ve çoklu doğrusal bağlantı nedeniyle L2 düzenlileştirmeli Ridge ve doğrusal regresyon modelleri ağaç topluluğunun önüne geçmiştir.

### Çalıştırma

```bash
pip install -r requirements.txt
python odevi_calistir.py
```

> **Not:** Ders kapsamında kullanılan `.csv` veri dosyaları (`G01_Iris_Cicekleri.csv`, `G02_Kimyasal_Olcumler.csv`, `G03_Diyabet_Ilerleme_Verisi.csv`) bu depoya dahil edilmemiştir. Kodu çalıştırmadan önce bu dosyaları proje ana dizinine ekleyiniz.

---

## Tech Stack

- **Language:** Python
- **Libraries:** `pandas`, `scikit-learn`
- **Author:** Esra Hatipoğlu — [GitHub](https://github.com/EsraHatipoglu)
