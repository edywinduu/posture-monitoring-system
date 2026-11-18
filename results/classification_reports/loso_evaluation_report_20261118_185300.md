# Laporan Evaluasi Klasifikasi Postur Kerja Laptop (LOSO Cross-Validation)

- **Dibuat pada**: 2026-11-18T18:53:00+08:00
- **Skema Dataset**: `schema_version=1.1.0`, `feature_version=1.0.0`, `calibration_version=1.0.0`
- **Scaler & Class Weight**: `scaler=standard`, `class_weight=balanced`, `seed=42`

> [!NOTE]
> **Metodologi Evaluasi Anti-Leakage:** Seluruh model dievaluasi dengan **Leave-One-Subject-Out (LOSO)** berdasarkan `participant_id`. *Scaler* hanya di-*fit* pada data latih di tiap fold. **Rata-rata Per Partisipan (Subject-Level Mean ± SD)** adalah metrik utama penelitian karena frame berurutan dalam satu sesi memiliki autokorelasi temporal.

## 1. Perbandingan Utama: Fitur Mentah (`raw_*`) vs Terkalibrasi (`cal_*`)

| Model | Raw Macro-F1 (Mean±SD) | Calibrated Macro-F1 (Mean±SD) | Δ Macro-F1 | Raw Acc (Mean±SD) | Calibrated Acc (Mean±SD) | Δ Acc | Subjek Membaik (F1) | Wilcoxon p (F1) |
|---|---|---|---|---|---|---|---|---|
| **Rule-Based Baseline** | 62.58% ± 23.56% | 73.15% ± 20.55% | **+10.57%** | 68.06% ± 20.29% | 77.42% ± 17.88% | **+9.36%** | 15/20 | 0.0121 |
| **Random Forest** | 63.56% ± 23.64% | 70.48% ± 21.02% | **+6.92%** | 68.75% ± 20.79% | 74.42% ± 19.88% | **+5.67%** | 10/20 | 0.3118 |
| **SVM (RBF)** | 63.10% ± 21.06% | 69.89% ± 19.00% | **+6.79%** | 68.67% ± 18.76% | 74.44% ± 17.57% | **+5.76%** | 12/20 | 0.1650 |
| **MLP Neural Net** | 63.21% ± 24.15% | 71.09% ± 22.59% | **+7.88%** | 68.32% ± 21.06% | 74.34% ± 21.42% | **+6.02%** | 9/20 | 0.5459 |

## 2. Ringkasan Detail Skenario Fitur `calibrated`

| Model | Subject Acc (Mean±SD) | Subject Macro-F1 (Mean±SD) | Median F1 (IQR) | Pooled OOF Acc | Pooled OOF Macro-F1 | Waktu Latih Total |
|---|---|---|---|---|---|---|
| **Rule-Based Baseline** | 77.42% ± 17.88% | 73.15% ± 20.55% | 67.02% (28.20%) | 77.32% | 76.64% | 0.02s |
| **Random Forest** | 74.42% ± 19.88% | 70.48% ± 21.02% | 69.42% (20.10%) | 74.07% | 73.70% | 23.19s |
| **SVM (RBF)** | 74.44% ± 17.57% | 69.89% ± 19.00% | 68.71% (17.53%) | 74.18% | 73.81% | 106.01s |
| **MLP Neural Net** | 74.34% ± 21.42% | 71.09% ± 22.59% | 66.78% (28.43%) | 73.94% | 73.75% | 204.81s |

### Metrik Per Kelas (Pooled OOF) — `calibrated`

#### Rule-Based Baseline

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 87.62% | 88.40% | **88.01%** | 11613 |
| `kepala_maju` | 69.34% | 63.86% | **66.49%** | 11219 |
| `membungkuk` | 74.40% | 62.05% | **67.66%** | 11021 |
| `miring` | 76.49% | 94.12% | **84.39%** | 11336 |

#### Random Forest

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 82.20% | 89.93% | **85.89%** | 11613 |
| `kepala_maju` | 60.65% | 67.39% | **63.85%** | 11219 |
| `membungkuk` | 60.84% | 52.74% | **56.50%** | 11021 |
| `miring` | 92.26% | 85.16% | **88.57%** | 11336 |

#### SVM (RBF)

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 85.25% | 90.46% | **87.78%** | 11613 |
| `kepala_maju` | 58.17% | 66.98% | **62.27%** | 11219 |
| `membungkuk` | 60.89% | 51.26% | **55.66%** | 11021 |
| `miring` | 92.30% | 86.89% | **89.51%** | 11336 |

#### MLP Neural Net

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 82.93% | 88.21% | **85.49%** | 11613 |
| `kepala_maju` | 62.69% | 61.50% | **62.09%** | 11219 |
| `membungkuk` | 57.45% | 58.25% | **57.85%** | 11021 |
| `miring` | 92.41% | 86.86% | **89.55%** | 11336 |

## 2. Ringkasan Detail Skenario Fitur `raw`

| Model | Subject Acc (Mean±SD) | Subject Macro-F1 (Mean±SD) | Median F1 (IQR) | Pooled OOF Acc | Pooled OOF Macro-F1 | Waktu Latih Total |
|---|---|---|---|---|---|---|
| **Rule-Based Baseline** | 68.06% ± 20.29% | 62.58% ± 23.56% | 65.06% (36.89%) | 67.51% | 67.04% | 0.02s |
| **Random Forest** | 68.75% ± 20.79% | 63.56% ± 23.64% | 66.37% (37.55%) | 68.19% | 68.35% | 25.52s |
| **SVM (RBF)** | 68.67% ± 18.76% | 63.10% ± 21.06% | 65.57% (29.06%) | 68.05% | 67.83% | 128.07s |
| **MLP Neural Net** | 68.32% ± 21.06% | 63.21% ± 24.15% | 64.52% (39.28%) | 67.37% | 67.45% | 136.16s |

### Metrik Per Kelas (Pooled OOF) — `raw`

#### Rule-Based Baseline

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 90.06% | 62.64% | **73.89%** | 11613 |
| `kepala_maju` | 48.81% | 51.91% | **50.32%** | 11219 |
| `membungkuk` | 67.06% | 58.38% | **62.42%** | 11021 |
| `miring` | 70.42% | 96.82% | **81.54%** | 11336 |

#### Random Forest

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 80.52% | 78.32% | **79.40%** | 11613 |
| `kepala_maju` | 55.48% | 50.62% | **52.94%** | 11219 |
| `membungkuk` | 51.77% | 62.61% | **56.67%** | 11021 |
| `miring` | 88.49% | 80.63% | **84.38%** | 11336 |

#### SVM (RBF)

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 78.64% | 83.13% | **80.82%** | 11613 |
| `kepala_maju` | 61.89% | 48.05% | **54.10%** | 11219 |
| `membungkuk` | 47.11% | 56.73% | **51.47%** | 11021 |
| `miring` | 86.48% | 83.39% | **84.91%** | 11336 |

#### MLP Neural Net

| Kelas | Precision | Recall | F1-Score | Support (Frame) |
|---|---|---|---|---|
| `tegak` | 80.96% | 73.74% | **77.18%** | 11613 |
| `kepala_maju` | 59.99% | 44.81% | **51.30%** | 11219 |
| `membungkuk` | 49.30% | 70.42% | **58.00%** | 11021 |
| `miring` | 86.68% | 80.20% | **83.32%** | 11336 |

## 3. Model Terbaik yang Disimpan (`models/classifiers/`)

- **Skenario `raw`**: `Random Forest` (Subject Macro-F1 = 63.56%, Accuracy = 68.75%) -> `models/classifiers/best_model_raw.joblib`
- **Skenario `calibrated`**: `Rule-Based Baseline` (Subject Macro-F1 = 73.15%, Accuracy = 77.42%) -> `models/classifiers/best_model_calibrated.joblib`
