# 🌍 KPK-Earthquake-ML

**Machine Learning–Based Seismicity Analysis of Khyber Pakhtunkhwa, Pakistan**
*Spatiotemporal Patterns, Gutenberg–Richter Statistics, and Seismic Hazard Implications*

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![Google Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-orange?logo=googlecolab)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Journal: Natural Hazards](https://img.shields.io/badge/Journal-Natural%20Hazards%20(under%20review)-red)](https://link.springer.com/journal/11069)
[![DOI](https://img.shields.io/badge/DOI-pending-lightgrey)](#)

> **Authors:** Akbar Ali, Rongyi Qian, Saleem Khan, Muhammad Bilal Hussain
> **Affiliation:** China University of Geosciences, Beijing (CUGB)
> **Status:** Under review — *Natural Hazards* (Springer, Q1)

---

## 📌 Overview

This repository contains the complete, reproducible Python pipeline for the seismicity analysis of **Khyber Pakhtunkhwa (KPK), Pakistan** — one of the most seismically active regions in South Asia, situated at the convergence of the Indian and Eurasian tectonic plates.

Using an instrumental earthquake catalogue of **493 events (February 2015 – May 2026)**, spanning latitudes **31.39°–36.97°N** and longitudes **69.01°–74.88°E**, we apply ten regression algorithms and seven classification models to predict:

- 🎯 Earthquake **magnitude** (Richter scale)
- 🎯 Focal **depth** (km)
- 🎯 Seismic **energy** (log₁₀ E, ergs)
- 🎯 Modified Mercalli **intensity class** (5 categories)

Key findings include a Gutenberg–Richter **b-value of 0.456** (diagnostic of a high-stress compressional thrust regime), and **Random Forest** achieving the best magnitude prediction (R² = 0.469, RMSE = 0.527 M). **SHAP** explainability confirms that calendar year, longitude, and latitude are the dominant predictors, directly reflecting the dual seismogenic architecture of shallow MBT-related seismicity in the east and deep Hindu Kush seismicity in the west.

---

## 🗂️ Repository Structure

```
KPK-Earthquake-ML/
│
├── 📓 kpk_earthquake_journal.py      # Main analysis script (Google Colab ready)
│
├── 📁 data/
│   └── kpk_earthquake_data.xlsx      # Raw earthquake catalogue (493 events)
│
├── 📁 outputs/
│   ├── 📁 figures/                   # 25 publication-quality PDF figures (1200 DPI)
│   └── 📁 csv/                       # 16 CSV result files
│
├── 📁 notebooks/
│   └── KPK_Earthquake_ML.ipynb       # Jupyter/Colab notebook version
│
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
└── README.md                         # This file
```

---

## 📊 Dataset

| Attribute | Value |
|---|---|
| Total events (clean) | 493 |
| Date range | 26 Feb 2015 – 02 May 2026 |
| Magnitude range | 0.7 – 5.6 M |
| Mean magnitude | 3.34 ± 0.73 M |
| Depth range | 4 – 297 km |
| Mean depth | 34.86 ± 37.73 km |
| Latitude range | 31.39°N – 36.97°N |
| Longitude range | 69.01°E – 74.88°E |
| Geographic centroid | 34.53°N, 72.28°E |
| Data source | Pakistan Meteorological Department (PMD) |

**Input features (8):** `Lat`, `Lon`, `Year`, `Month`, `DayOfYear`, `DayOfWeek`, `Hour`, `Minute`

---

## 🤖 Models

### Regression (10 models, 3 targets)

| Model | Category | Magnitude R² | Depth R² | Energy R² |
|---|---|---|---|---|
| **Random Forest** | Ensemble | **0.469** | 0.109 | **0.473** |
| Extra Trees | Ensemble | 0.454 | **0.129** | 0.472 |
| Gradient Boosting | Ensemble | 0.357 | −0.004 | 0.355 |
| XGBoost | Boosting | 0.333 | −0.014 | 0.337 |
| LightGBM | Boosting | 0.317 | −0.145 | 0.317 |
| Ridge Regression | Linear | 0.028 | 0.032 | 0.028 |
| ElasticNet | Linear | 0.034 | 0.042 | 0.039 |
| SVR (RBF) | Kernel | −0.030 | −0.028 | 0.002 |
| KNN | Instance | −0.011 | −0.126 | −0.011 |
| MLP (ANN) | Neural | 0.065 | 0.065 | −0.036 |

### Classification (7 models, intensity target)

| Model | Accuracy |
|---|---|
| **Random Forest** | **65.66%** |
| **XGBoost** | **65.66%** |
| LightGBM | 62.63% |
| Gradient Boosting | 59.60% |
| KNN | 56.57% |
| SVC (RBF) | 54.55% |
| MLP (ANN) | 53.54% |

---

## 📈 Outputs

### Figures (25 PDFs @ 1200 DPI)

| Figure | Description |
|---|---|
| Fig 01 | Spatial distribution coloured by magnitude & depth |
| Fig 02 | Magnitude frequency histogram, KDE, CDF |
| Fig 03 | Depth distribution by ISC category |
| Fig 04 | Temporal seismicity patterns (annual, monthly, hourly) |
| Fig 05 | Gutenberg–Richter frequency–magnitude relation |
| Fig 06 | Magnitude vs depth (scatter, boxplot, hexbin) |
| Fig 07 | Seismic energy analysis |
| Fig 08 | Pearson correlation heatmap |
| Fig 09 | R² comparison — all models × all targets |
| Fig 10 | Predicted vs actual — best model per target |
| Fig 11 | Residual analysis (4-panel) |
| Fig 12 | 5-fold cross-validation boxplots |
| Fig 13 | RMSE heatmap (models × targets) |
| Fig 14 | Feature importance — RF vs XGBoost |
| Fig 15 | SHAP beeswarm + bar chart |
| Fig 16 | XGBoost learning curves |
| Fig 17 | Intensity classification accuracy |
| Fig 18 | Confusion matrix (raw + normalised) |
| Fig 19 | Comprehensive model scorecard |
| Fig 20 | Intensity class distribution |
| Fig 21 | Most active epicentral localities |
| Fig 22 | Taylor diagram |
| Fig 23 | Spatial interpolation heatmaps |
| Fig 24 | Normalised performance radar chart |
| Fig 25 | Cumulative seismicity timeline |

### CSV Files (16)

| File | Contents |
|---|---|
| `CSV_01_processed_dataset.csv` | Full cleaned dataset with all engineered features |
| `CSV_02_descriptive_statistics.csv` | Summary statistics for all variables |
| `CSV_03_events_per_year.csv` | Annual seismicity counts and mean metrics |
| `CSV_04_depth_category_summary.csv` | Depth class statistics (Shallow/Intermediate/Deep) |
| `CSV_05_monthly_seismicity.csv` | Monthly event counts and mean magnitudes |
| `CSV_06_reg_metrics_Magnitude.csv` | All regression metrics — Magnitude target |
| `CSV_06_reg_metrics_Depth_km.csv` | All regression metrics — Depth target |
| `CSV_06_reg_metrics_log10_Energy.csv` | All regression metrics — Energy target |
| `CSV_07_classification_metrics.csv` | Classification accuracy and per-class F1 scores |
| `CSV_08_feature_importance.csv` | RF and XGBoost feature importance scores |
| `CSV_09_shap_values.csv` | SHAP values for all 493 events × 8 features |
| `CSV_10_shap_ranking.csv` | Mean |SHAP| global feature ranking |
| `CSV_11_full_predictions.csv` | Best-model predictions on full dataset |
| `CSV_12_gutenberg_richter.csv` | G–R cumulative counts and log₁₀N values |
| `CSV_13_correlation_matrix.csv` | Pearson correlation matrix |
| `CSV_14_top_epicentres.csv` | Top 15 most active epicentral localities |

---

## ⚙️ How to Run

### Option A — Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `kpk_earthquake_data.xlsx` to your Colab session or mount Google Drive
3. Upload `kpk_earthquake_journal.py` and run it cell by cell, **or** open the `.ipynb` notebook directly
4. All outputs save to a `kpk_outputs/` folder

```python
# Install dependencies (first cell in Colab)
!pip install xgboost lightgbm shap scikit-learn openpyxl scipy --quiet
```

### Option B — Local environment

```bash
# 1. Clone the repository
git clone https://github.com/akbarali-1/KPK-Earthquake-ML.git
cd KPK-Earthquake-ML

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the analysis
python kpk_earthquake_journal.py
```

> **Note:** Set `FILE = 'data/kpk_earthquake_data.xlsx'` at line ~85 of the script when running locally.

---

## 📦 Dependencies

```
python >= 3.10
numpy >= 1.24
pandas >= 1.5
matplotlib >= 3.6
scipy >= 1.10
scikit-learn >= 1.2
xgboost >= 1.7
lightgbm >= 3.3
shap >= 0.41
openpyxl >= 3.0
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🔑 Key Results

```
Gutenberg–Richter:    log₁₀ N = 3.536 − 0.456 × M    (r = −0.900)
b-value:              0.456  →  compressional thrust regime (low stress)
Best regression:      Random Forest  |  R² = 0.469, RMSE = 0.527 M
Best classification:  Random Forest + XGBoost  |  Accuracy = 65.66%
Top SHAP predictor:   Year  (mean |SHAP| = 0.220)
Most active city:     Chitral  (58 events, mean M = 3.52, max M = 5.6)
Highest mean mag:     Bannu    (mean M = 3.96, max M = 5.5)
Depth distribution:   Shallow 79.3% / Intermediate 9.5% / Deep 11.2%
```

---

## 🗺️ Study Area

Khyber Pakhtunkhwa (KPK), Pakistan — situated at the convergence of the **Indian** and **Eurasian** tectonic plates, bounded by:

- **Latitude:** 31.39°N – 36.97°N
- **Longitude:** 69.01°E – 74.88°E
- **Key structures:** Main Mantle Thrust (MMT), Main Boundary Thrust (MBT), Main Frontal Thrust (MFT), Karakoram Fault, Hindu Kush deep seismic zone (depths 70–297 km)

---

## 📝 Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{ali2026kpk,
  title     = {Machine Learning--Based Seismicity Analysis of Khyber Pakhtunkhwa,
               Pakistan: Spatiotemporal Patterns, Gutenberg--Richter Statistics,
               and Seismic Hazard Implications},
  author    = {Ali, Akbar and Qian, Rongyi and Khan, Saleem and Hussain, Muhammad Bilal},
  journal   = {Natural Hazards},
  year      = {2026},
  note      = {Under review},
  doi       = {pending}
}
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

You are free to use, modify, and distribute this code for academic and research purposes with attribution.

---

## 🤝 Contact

| Author | Role | Email |
|---|---|---|
| **Akbar Ali** | Lead researcher, code, analysis | sk1422916@gmail.com / harry@email.cugb.edu.cn |
| **Prof. Rongyi Qian** | Corresponding author / supervisor | rongyiqian@cugb.edu.cn |
| **Saleem Khan** | Tectonic mapping (Fig. 1) | skhan@geo.qau.edu.pk |
| **Muhammad Bilal Hussain** | Co-author | bilalh031@gmail.com |

**Department of Geophysics and Information Technology**
China University of Geosciences, Beijing (CUGB), 100083, China

---

## ⭐ Acknowledgements

The authors thank the **Pakistan Meteorological Department (PMD)** for maintaining the seismological monitoring network in Khyber Pakhtunkhwa and for making the earthquake catalogue publicly available. This study was conducted at the **Key Laboratory of Intraplate Volcanoes and Earthquakes, China University of Geosciences, Beijing, Ministry of Education**.

---

<p align="center">
  <img src="https://img.shields.io/github/stars/akbarali-1/KPK-Earthquake-ML?style=social" alt="Stars"/>
  <img src="https://img.shields.io/github/forks/akbarali-1/KPK-Earthquake-ML?style=social" alt="Forks"/>
</p>
