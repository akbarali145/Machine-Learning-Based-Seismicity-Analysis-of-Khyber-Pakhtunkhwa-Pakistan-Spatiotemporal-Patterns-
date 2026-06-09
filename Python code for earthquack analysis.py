# =============================================================================
#  Targets : Magnitude, Depth, log10(Seismic Energy)
#  Models  : RF, XGBoost, LightGBM, Gradient Boosting, Extra Trees,
#             Ridge, ElasticNet, KNN, SVR, MLP
# Author : Akbar Ali
# =============================================================================

# ── CELL 0: Install (run once in Colab) ──────────────────────────────────────
# !pip install xgboost lightgbm shap scikit-learn openpyxl scipy --quiet

# ── CELL 1: Imports ──────────────────────────────────────────────────────────
import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats
from scipy.stats import probplot, gaussian_kde, linregress, pearsonr
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (train_test_split, KFold,
                                     cross_val_score, learning_curve)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              r2_score, accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.linear_model  import Ridge, ElasticNet
from sklearn.ensemble      import (RandomForestRegressor, GradientBoostingRegressor,
                                    ExtraTreesRegressor, RandomForestClassifier,
                                    GradientBoostingClassifier)
from sklearn.svm           import SVR, SVC
from sklearn.neighbors     import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
import xgboost  as xgb
import lightgbm as lgb

# =============================================================================
#  GLOBAL AESTHETICS  (journal style)
# =============================================================================
DPI = 1200
FONT = 'DejaVu Sans'
plt.rcParams.update({
    'font.family'       : FONT,
    'font.size'         : 9,
    'axes.titlesize'    : 10,
    'axes.labelsize'    : 9,
    'xtick.labelsize'   : 8,
    'ytick.labelsize'   : 8,
    'legend.fontsize'   : 7.5,
    'legend.framealpha' : 0.85,
    'axes.linewidth'    : 0.8,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'axes.grid'         : True,
    'grid.linewidth'    : 0.4,
    'grid.alpha'        : 0.35,
    'figure.dpi'        : 150,      # screen preview
    'savefig.dpi'       : DPI,
    'pdf.fonttype'      : 42,       # embeds fonts in PDF
})

# Colour palette
C1  = '#1A5276'   # deep blue
C2  = '#C0392B'   # red
C3  = '#1E8449'   # green
C4  = '#884EA0'   # purple
C5  = '#CA6F1E'   # orange
C6  = '#148F77'   # teal
C7  = '#B7950B'   # gold
PAL = [C1,C2,C3,C4,C5,C6,C7]

CMAP_D  = 'RdYlBu_r'
CMAP_S  = 'viridis'

# Output directory
OUT = 'kpk_outputs'
os.makedirs(OUT, exist_ok=True)

def savefig(name):
    path = f'{OUT}/{name}.pdf'
    plt.savefig(path, dpi=DPI, bbox_inches='tight', format='pdf')
    plt.close('all')
    print(f'  ✓ {path}')

def rmse(yt, yp): return np.sqrt(mean_squared_error(yt, yp))

# =============================================================================
#  SECTION 1 — LOAD & PARSE
# =============================================================================
print('='*65)
print(' SECTION 1 — DATA LOADING & PREPROCESSING')
print('='*65)

# ── In Colab: upload file or mount Drive ─────────────────────────────────────
# Option A — upload:
#   from google.colab import files
#   up = files.upload()
#   FILE = list(up.keys())[0]
# Option B — Google Drive:
#   from google.colab import drive; drive.mount('/content/drive')
#   FILE = '/content/drive/MyDrive/kpk_earthquake_data.xlsx'
# Option C — local path (change as needed):
FILE = 'kpk_earthquake_data.xlsx'

df_raw = pd.read_excel(FILE)
print(f'Raw data: {df_raw.shape[0]} rows × {df_raw.shape[1]} cols')

# ── Coordinate parser ─────────────────────────────────────────────────────────
def parse_coord(series):
    """Handles '34.82 N', '34..96 N', plain floats, etc."""
    def _one(val):
        s = str(val).strip().upper()
        for c in 'NSEW': s = s.replace(c, '')
        s = re.sub(r'\.{2,}', '.', s.strip())
        s = re.sub(r'[^\d.]', '', s)
        parts = s.split('.')
        if len(parts) > 2:
            s = parts[0] + '.' + ''.join(parts[1:])
        try:    return float(s)
        except: return np.nan
    return series.apply(_one)

df = df_raw.copy()
df['Lat'] = parse_coord(df['Latitude'])
df['Lon'] = parse_coord(df['Longitude'])

# Date & time features
df['Date_dt']   = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce')
df['Year']      = df['Date_dt'].dt.year.astype('Int64')
df['Month']     = df['Date_dt'].dt.month.astype('Int64')
df['DayOfYear'] = df['Date_dt'].dt.dayofyear.astype('Int64')
df['DayOfWeek'] = df['Date_dt'].dt.dayofweek.astype('Int64')
df['Hour']      = (df['Origin Time (UTC)'].astype(str)
                     .str.extract(r'^(\d+)')[0].astype(float))
df['Minute']    = (df['Origin Time (UTC)'].astype(str)
                     .str.extract(r'^\d+:(\d+)')[0].astype(float))

# Drop malformed rows
before = len(df)
df.dropna(subset=['Lat','Lon','Magnitude','Depth (km)','Year','Month','Hour'],
          inplace=True)
print(f'Dropped {before-len(df)} rows with NaN in key fields')

# Remove clearly erroneous magnitudes (> 8 Richter for this region)
outlier_mask = df['Magnitude'] > 8.0
print(f'Removed {outlier_mask.sum()} magnitude outliers (M > 8.0): '
      f'{sorted(df.loc[outlier_mask,"Magnitude"].unique())}')
df = df[~outlier_mask].copy()
print(f'Final dataset: {len(df)} events\n')

# Engineered features
df['log10_Energy'] = 11.8 + 1.5 * df['Magnitude']   # Gutenberg–Richter energy proxy
df['Inter_event_sec'] = (df['Date_dt'].diff().dt.total_seconds()
                          .abs().fillna(0))

# Depth classification (ISC standard)
def depth_label(d):
    if d <= 35:  return 'Shallow'
    elif d <= 70: return 'Intermediate'
    else:         return 'Deep'
df['Depth_cat'] = df['Depth (km)'].apply(depth_label)

# Intensity proxy (Modified Mercalli)
def intensity_label(m):
    if m < 2.0:   return 'Micro (<2)'
    elif m < 3.0: return 'Minor (2–3)'
    elif m < 4.0: return 'Light (3–4)'
    elif m < 5.0: return 'Moderate (4–5)'
    else:         return 'Strong (≥5)'
df['Intensity'] = df['Magnitude'].apply(intensity_label)
le_int = LabelEncoder()
df['Intensity_enc'] = le_int.fit_transform(df['Intensity'])

# Extract nearest city from Region string
df['City'] = df['Region'].str.extract(r'(?:of|Of)\s+(.+?),', expand=False).str.strip()

print('Feature snapshot:')
print(df[['Lat','Lon','Year','Month','Hour','Magnitude','Depth (km)',
          'log10_Energy','Depth_cat','Intensity']].head(5).to_string(index=False))

# =============================================================================
#  SECTION 2 — SAVE ALL CSVs
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 2 — CSV EXPORTS')
print('-'*65)

# 2.1 Full processed dataset
df.to_csv(f'{OUT}/CSV_01_processed_dataset.csv', index=False)
print('✓ CSV_01_processed_dataset.csv')

# 2.2 Descriptive statistics
desc = df[['Magnitude','Depth (km)','log10_Energy','Lat','Lon',
           'Year','Month','Hour']].describe().round(4)
desc.to_csv(f'{OUT}/CSV_02_descriptive_statistics.csv')
print('✓ CSV_02_descriptive_statistics.csv')

# 2.3 Events per year
yr = df.groupby('Year').agg(
    Count=('Magnitude','count'),
    Mean_Mag=('Magnitude','mean'),
    Max_Mag=('Magnitude','max'),
    Mean_Depth=('Depth (km)','mean')).round(3)
yr.to_csv(f'{OUT}/CSV_03_events_per_year.csv')
print('✓ CSV_03_events_per_year.csv')

# 2.4 Depth category summary
dc = df.groupby('Depth_cat').agg(
    Count=('Magnitude','count'),
    Mean_Mag=('Magnitude','mean'),
    Mean_Depth=('Depth (km)','mean'),
    Max_Depth=('Depth (km)','max')).round(3)
dc.to_csv(f'{OUT}/CSV_04_depth_category_summary.csv')
print('✓ CSV_04_depth_category_summary.csv')

# 2.5 Monthly seismicity
mon = df.groupby('Month').agg(
    Count=('Magnitude','count'),
    Mean_Mag=('Magnitude','mean'),
    Std_Mag=('Magnitude','std')).round(3)
mon.to_csv(f'{OUT}/CSV_05_monthly_seismicity.csv')
print('✓ CSV_05_monthly_seismicity.csv')

# =============================================================================
#  SECTION 3 — MACHINE LEARNING SETUP
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 3 — ML SETUP')
print('-'*65)

FEATURES = ['Lat','Lon','Year','Month','DayOfWeek','Hour','Minute','DayOfYear']

REG_TARGETS = {
    'Magnitude'      : 'Magnitude',
    'Depth_km'       : 'Depth (km)',
    'log10_Energy'   : 'log10_Energy',
}

CLF_TARGET   = 'Intensity_enc'
CLASS_NAMES  = le_int.classes_

X_all    = df[FEATURES].values
scaler   = StandardScaler()
X_sc     = scaler.fit_transform(X_all)
kf       = KFold(n_splits=5, shuffle=True, random_state=42)

# Models (tree-based on raw, linear/kernel on scaled)
TREE_MODELS = {
    'Random Forest'       : RandomForestRegressor(n_estimators=300, max_depth=10,
                                                   random_state=42, n_jobs=-1),
    'Extra Trees'         : ExtraTreesRegressor(n_estimators=300, max_depth=10,
                                                random_state=42, n_jobs=-1),
    'Gradient Boosting'   : GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                                       learning_rate=0.05, random_state=42),
    'XGBoost'             : xgb.XGBRegressor(n_estimators=200, max_depth=4,
                                              learning_rate=0.05, random_state=42,
                                              verbosity=0),
    'LightGBM'            : lgb.LGBMRegressor(n_estimators=200, max_depth=4,
                                               learning_rate=0.05, random_state=42,
                                               verbose=-1),
}
SCALED_MODELS = {
    'Ridge Regression'    : Ridge(alpha=1.0),
    'ElasticNet'          : ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
    'KNN'                 : KNeighborsRegressor(n_neighbors=7),
    'SVR (RBF)'           : SVR(kernel='rbf', C=10, epsilon=0.1),
    'MLP (ANN)'           : MLPRegressor(hidden_layer_sizes=(128,64,32),
                                          max_iter=2000, random_state=42,
                                          early_stopping=True),
}
ALL_MODELS = {**TREE_MODELS, **SCALED_MODELS}

print(f'Features ({len(FEATURES)}): {FEATURES}')
print(f'Regression targets: {list(REG_TARGETS.keys())}')
print(f'Classification target: Intensity ({len(CLASS_NAMES)} classes)')
print(f'Total models: {len(ALL_MODELS)}')

# =============================================================================
#  SECTION 4 — TRAIN REGRESSION MODELS
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 4 — REGRESSION TRAINING')
print('-'*65)

def get_X(mname):
    return X_sc if mname in SCALED_MODELS else X_all

all_reg = {}   # all_reg[target][model] = metrics dict

for tname, tcol in REG_TARGETS.items():
    y = df[tcol].values
    print(f'\n  ▶ Target: {tname}')
    all_reg[tname] = {}
    for mname, model in ALL_MODELS.items():
        Xm   = get_X(mname)
        Xtr,Xte,ytr,yte = train_test_split(Xm, y, test_size=0.2, random_state=42)
        model.fit(Xtr, ytr)
        ypr  = model.predict(Xte)
        cv_r2   = cross_val_score(model, Xm, y, cv=kf, scoring='r2', n_jobs=-1)
        cv_rmse = cross_val_score(model, Xm, y, cv=kf,
                                  scoring='neg_root_mean_squared_error', n_jobs=-1)
        all_reg[tname][mname] = dict(
            Test_R2     = r2_score(yte, ypr),
            Test_RMSE   = rmse(yte, ypr),
            Test_MAE    = mean_absolute_error(yte, ypr),
            CV_R2_mean  = cv_r2.mean(),
            CV_R2_std   = cv_r2.std(),
            CV_R2_folds = cv_r2,
            CV_RMSE_mean= -cv_rmse.mean(),
            CV_RMSE_std = cv_rmse.std(),
            y_test      = yte,
            y_pred      = ypr,
        )
        r = all_reg[tname][mname]
        print(f'    {mname:22s}  R²={r["Test_R2"]:+.3f}  RMSE={r["Test_RMSE"]:.4f}  '
              f'MAE={r["Test_MAE"]:.4f}  CV-R²={r["CV_R2_mean"]:.3f}±{r["CV_R2_std"]:.3f}')

# Save regression metrics CSVs
for tname in REG_TARGETS:
    rows = []
    for mname, d in all_reg[tname].items():
        rows.append({'Model': mname, 'Test_R2': d['Test_R2'],
                     'Test_RMSE': d['Test_RMSE'], 'Test_MAE': d['Test_MAE'],
                     'CV_R2_mean': d['CV_R2_mean'], 'CV_R2_std': d['CV_R2_std'],
                     'CV_RMSE_mean': d['CV_RMSE_mean'], 'CV_RMSE_std': d['CV_RMSE_std']})
    pd.DataFrame(rows).sort_values('Test_R2', ascending=False).to_csv(
        f'{OUT}/CSV_06_reg_metrics_{tname}.csv', index=False)
    print(f'\n✓ CSV_06_reg_metrics_{tname}.csv')

# Identify best model per target
best_reg = {t: max(all_reg[t], key=lambda k: all_reg[t][k]['Test_R2'])
            for t in REG_TARGETS}
print('\nBest models:')
for t, m in best_reg.items():
    print(f'  {t}: {m}  (R²={all_reg[t][m]["Test_R2"]:.3f})')

# =============================================================================
#  SECTION 5 — CLASSIFICATION
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 5 — CLASSIFICATION (Intensity)')
print('-'*65)

y_clf = df[CLF_TARGET].values
Xtr_c,Xte_c,ytr_c,yte_c = train_test_split(X_sc, y_clf, test_size=0.2,
                                             random_state=42, stratify=y_clf)
CLF_MODELS = {
    'Random Forest'     : RandomForestClassifier(n_estimators=300, max_depth=10,
                                                  random_state=42, n_jobs=-1),
    'Gradient Boosting' : GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                                      learning_rate=0.05, random_state=42),
    'XGBoost'           : xgb.XGBClassifier(n_estimators=200, max_depth=4,
                                              learning_rate=0.05, random_state=42,
                                              verbosity=0, eval_metric='mlogloss'),
    'LightGBM'          : lgb.LGBMClassifier(n_estimators=200, max_depth=4,
                                               learning_rate=0.05, random_state=42,
                                               verbose=-1),
    'SVC (RBF)'         : SVC(kernel='rbf', C=10, probability=True),
    'KNN'               : KNeighborsClassifier(n_neighbors=7),
    'MLP (ANN)'         : MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=2000,
                                         random_state=42, early_stopping=True),
}

clf_results = {}
for mname, model in CLF_MODELS.items():
    model.fit(Xtr_c, ytr_c)
    ypr_c = model.predict(Xte_c)
    acc   = accuracy_score(yte_c, ypr_c)
    clf_results[mname] = {'Accuracy': acc, 'y_test': yte_c, 'y_pred': ypr_c}
    print(f'  {mname:22s}  Accuracy={acc:.3f}')

best_clf = max(clf_results, key=lambda k: clf_results[k]['Accuracy'])

# Save classification report
clf_rows = []
for mname, res in clf_results.items():
    rep = classification_report(res['y_test'], res['y_pred'],
                                 target_names=CLASS_NAMES, output_dict=True)
    row = {'Model': mname, 'Accuracy': res['Accuracy']}
    for cls in CLASS_NAMES:
        if cls in rep:
            row[f'{cls}_Precision'] = rep[cls]['precision']
            row[f'{cls}_Recall']    = rep[cls]['recall']
            row[f'{cls}_F1']        = rep[cls]['f1-score']
    clf_rows.append(row)
pd.DataFrame(clf_rows).sort_values('Accuracy', ascending=False).to_csv(
    f'{OUT}/CSV_07_classification_metrics.csv', index=False)
print('\n✓ CSV_07_classification_metrics.csv')

# =============================================================================
#  SECTION 6 — FEATURE IMPORTANCE & SHAP
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 6 — FEATURE IMPORTANCE & SHAP')
print('-'*65)

# Train RF & XGB on full dataset for Magnitude
rf_full  = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
xgb_full = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                              random_state=42, verbosity=0)
y_mag = df['Magnitude'].values
rf_full.fit(X_all, y_mag);  xgb_full.fit(X_all, y_mag)

# RF importances
rf_imp  = pd.DataFrame({'Feature': FEATURES, 'RF_Importance': rf_full.feature_importances_})
xgb_imp = pd.DataFrame({'Feature': FEATURES, 'XGB_Importance': xgb_full.feature_importances_})
feat_df = rf_imp.merge(xgb_imp, on='Feature').sort_values('RF_Importance', ascending=False)
feat_df.to_csv(f'{OUT}/CSV_08_feature_importance.csv', index=False)
print('✓ CSV_08_feature_importance.csv')

# SHAP (XGBoost)
explainer  = shap.TreeExplainer(xgb_full)
shap_vals  = explainer.shap_values(X_all)
shap_df    = pd.DataFrame(shap_vals, columns=FEATURES)
shap_df.to_csv(f'{OUT}/CSV_09_shap_values.csv', index=False)
print('✓ CSV_09_shap_values.csv')

# Mean |SHAP| ranking
mean_shap = np.abs(shap_vals).mean(0)
shap_rank = pd.DataFrame({'Feature': FEATURES, 'Mean_Abs_SHAP': mean_shap})
shap_rank = shap_rank.sort_values('Mean_Abs_SHAP', ascending=False)
shap_rank.to_csv(f'{OUT}/CSV_10_shap_ranking.csv', index=False)
print('✓ CSV_10_shap_ranking.csv')

# =============================================================================
#  SECTION 7 — FULL PREDICTIONS CSV
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 7 — FULL PREDICTIONS CSV')
print('-'*65)

pred_rows = df[['Event ID','Date','Magnitude','Depth (km)','log10_Energy',
                'Lat','Lon','Year','Month','Intensity']].copy()
for tname, tcol in REG_TARGETS.items():
    bm = best_reg[tname]
    Xm = get_X(bm)
    m  = ALL_MODELS[bm]
    m.fit(Xm, df[tcol].values)
    pred_rows[f'Pred_{tname}_{bm.replace(" ","_")}'] = m.predict(Xm)
pred_rows.to_csv(f'{OUT}/CSV_11_full_predictions.csv', index=False)
print('✓ CSV_11_full_predictions.csv')

# Gutenberg-Richter data
mag_bins   = np.arange(df['Magnitude'].min(), df['Magnitude'].max()+0.2, 0.1)
counts_gr, _ = np.histogram(df['Magnitude'], bins=mag_bins)
cum_gr       = np.cumsum(counts_gr[::-1])[::-1]
mags_gr      = mag_bins[:-1]
valid_gr     = cum_gr > 0
sl, ic, rr, _, _ = linregress(mags_gr[valid_gr], np.log10(cum_gr[valid_gr]))
b_value = -sl
pd.DataFrame({'Magnitude': mags_gr[valid_gr],
              'CumCount'  : cum_gr[valid_gr],
              'log10_N'   : np.log10(cum_gr[valid_gr])}).to_csv(
    f'{OUT}/CSV_12_gutenberg_richter.csv', index=False)
print('✓ CSV_12_gutenberg_richter.csv')

# =============================================================================
#  SECTION 8 — TEXT REPORT
# =============================================================================
print('\n'+'-'*65)
print(' SECTION 8 — TEXT REPORT')
print('-'*65)

lines = []
lines += ['='*70,
          'KPK EARTHQUAKE SEISMICITY — ML ANALYSIS REPORT',
          'Generated automatically by kpk_earthquake_journal.py',
          '='*70, '']

lines += ['DATASET SUMMARY', '-'*40,
          f'  Total events (clean)  : {len(df)}',
          f'  Date range            : {df["Date_dt"].min().date()} — {df["Date_dt"].max().date()}',
          f'  Magnitude range       : {df["Magnitude"].min():.1f} — {df["Magnitude"].max():.1f}',
          f'  Mean magnitude        : {df["Magnitude"].mean():.3f} ± {df["Magnitude"].std():.3f}',
          f'  Depth range           : {df["Depth (km)"].min():.1f} — {df["Depth (km)"].max():.1f} km',
          f'  Mean depth            : {df["Depth (km)"].mean():.2f} ± {df["Depth (km)"].std():.2f} km',
          f'  Lat range             : {df["Lat"].min():.3f}°N — {df["Lat"].max():.3f}°N',
          f'  Lon range             : {df["Lon"].min():.3f}°E — {df["Lon"].max():.3f}°E',
          '']

lines += ['DEPTH CATEGORY BREAKDOWN', '-'*40]
for cat, row in dc.iterrows():
    lines.append(f'  {cat:20s}: {int(row["Count"])} events  '
                 f'Mean Mag={row["Mean_Mag"]:.3f}  Mean Depth={row["Mean_Depth"]:.1f} km')
lines.append('')

lines += ['INTENSITY CLASS DISTRIBUTION', '-'*40]
for cls in CLASS_NAMES:
    n = (df['Intensity'] == cls).sum()
    lines.append(f'  {cls:25s}: {n} events ({100*n/len(df):.1f}%)')
lines.append('')

lines += ['GUTENBERG-RICHTER LAW', '-'*40,
          f'  b-value               : {b_value:.4f}',
          f'  a-value (intercept)   : {ic:.4f}',
          f'  Correlation (r)       : {rr:.4f}',
          f'  Equation              : log₁₀(N) = {ic:.3f} − {b_value:.3f}·M',
          '']

lines += ['REGRESSION RESULTS (Test Set)', '-'*40]
for tname in REG_TARGETS:
    lines.append(f'\n  Target: {tname}')
    lines.append(f'  {"Model":<22} {"R²":>7} {"RMSE":>8} {"MAE":>8} {"CV-R²":>10}')
    lines.append('  ' + '-'*58)
    sorted_models = sorted(all_reg[tname].items(),
                           key=lambda x: x[1]['Test_R2'], reverse=True)
    for mname, d in sorted_models:
        lines.append(f'  {mname:<22} {d["Test_R2"]:+7.4f} {d["Test_RMSE"]:8.4f} '
                     f'{d["Test_MAE"]:8.4f} {d["CV_R2_mean"]:+7.4f}±{d["CV_R2_std"]:.4f}')

lines += ['', 'CLASSIFICATION RESULTS (Intensity)', '-'*40,
          f'  {"Model":<22} {"Accuracy":>10}']
lines.append('  ' + '-'*34)
for mname, res in sorted(clf_results.items(), key=lambda x: x[1]['Accuracy'], reverse=True):
    lines.append(f'  {mname:<22} {res["Accuracy"]:10.4f}')

lines += ['', 'FEATURE IMPORTANCE RANKING (RF — Magnitude)', '-'*40]
for _, row in feat_df.sort_values('RF_Importance', ascending=False).iterrows():
    lines.append(f'  {row["Feature"]:<14}: RF={row["RF_Importance"]:.4f}  '
                 f'XGB={row["XGB_Importance"]:.4f}')

lines += ['', 'SHAP MEAN |VALUE| RANKING (XGBoost — Magnitude)', '-'*40]
for _, row in shap_rank.iterrows():
    lines.append(f'  {row["Feature"]:<14}: {row["Mean_Abs_SHAP"]:.4f}')

lines += ['', '='*70, 'END OF REPORT', '='*70]

report_path = f'{OUT}/TXT_analysis_report.txt'
with open(report_path, 'w') as f:
    f.write('\n'.join(lines))
print(f'✓ {report_path}')

# =============================================================================
#  SECTION 9 — ALL FIGURES
# =============================================================================
print('\n'+'='*65)
print(' SECTION 9 — GENERATING ALL FIGURES (1200 DPI PDF)')
print('='*65)

month_names = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']
depth_colors = {'Shallow': C1, 'Intermediate': C3, 'Deep': C2}

# ─────────────────────────────────────────────────────────────────
#  FIG 01 — Study Area & Spatial Distribution
# ─────────────────────────────────────────────────────────────────
print('\nFig 01 — Spatial Distribution')
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle('Spatial Distribution of KPK Earthquake Events (2015–2026)',
             fontsize=11, fontweight='bold')

for ax, col, title, clab in zip(
        axes,
        ['Magnitude', 'Depth (km)'],
        ['(a) Coloured by Magnitude', '(b) Coloured by Depth (km)'],
        ['Magnitude (Richter)', 'Depth (km)']):
    sc = ax.scatter(df['Lon'], df['Lat'], c=df[col], cmap=CMAP_D,
                    s=18, alpha=0.7, edgecolors='none', linewidths=0.0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label(clab, fontsize=8)
    ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
    ax.set_title(title)
plt.tight_layout()
savefig('Fig01_spatial_distribution')

# ─────────────────────────────────────────────────────────────────
#  FIG 02 — Magnitude Frequency Distribution
# ─────────────────────────────────────────────────────────────────
print('Fig 02 — Magnitude Frequency')
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle('Magnitude Frequency Distribution', fontweight='bold')

# Histogram
ax = axes[0]
bins = np.arange(df['Magnitude'].min()-0.05, df['Magnitude'].max()+0.15, 0.1)
ax.hist(df['Magnitude'], bins=bins, color=C1, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Magnitude (Richter)'); ax.set_ylabel('Frequency')
ax.set_title('(a) Histogram')

# KDE
ax = axes[1]
kde = gaussian_kde(df['Magnitude'])
xkde = np.linspace(df['Magnitude'].min(), df['Magnitude'].max(), 300)
ax.plot(xkde, kde(xkde), color=C1, linewidth=1.8)
ax.fill_between(xkde, kde(xkde), alpha=0.18, color=C1)
ax.set_xlabel('Magnitude (Richter)'); ax.set_ylabel('Density')
ax.set_title('(b) Kernel Density Estimate')

# CDF
ax = axes[2]
sorted_m = np.sort(df['Magnitude'])
cdf      = np.arange(1, len(sorted_m)+1) / len(sorted_m)
ax.plot(sorted_m, cdf, color=C1, linewidth=1.8)
ax.set_xlabel('Magnitude (Richter)'); ax.set_ylabel('Cumulative Probability')
ax.set_title('(c) Empirical CDF')

plt.tight_layout()
savefig('Fig02_magnitude_frequency')

# ─────────────────────────────────────────────────────────────────
#  FIG 03 — Depth Distribution by Category
# ─────────────────────────────────────────────────────────────────
print('Fig 03 — Depth Distribution')
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle('Depth Distribution of KPK Earthquakes', fontweight='bold')

ax = axes[0]
ax.hist(df['Depth (km)'], bins=30, color=C2, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Depth (km)'); ax.set_ylabel('Frequency')
ax.set_title('(a) Overall Depth Histogram')

ax = axes[1]
for cat, col in depth_colors.items():
    sub = df[df['Depth_cat'] == cat]['Depth (km)']
    if len(sub) > 1:
        ax.hist(sub, bins=20, alpha=0.6, color=col, edgecolor='white',
                linewidth=0.3, label=cat)
ax.set_xlabel('Depth (km)'); ax.set_ylabel('Frequency')
ax.set_title('(b) By Depth Category')
ax.legend()

ax = axes[2]
cats   = ['Shallow','Intermediate','Deep']
counts_dc = [len(df[df['Depth_cat']==c]) for c in cats]
cols_dc   = [depth_colors[c] for c in cats]
bars = ax.bar(cats, counts_dc, color=cols_dc, edgecolor='white', linewidth=0.4)
for b, v in zip(bars, counts_dc):
    ax.text(b.get_x()+b.get_width()/2, v+1, str(v),
            ha='center', va='bottom', fontsize=8)
ax.set_ylabel('Count'); ax.set_title('(c) Event Count by Category')

plt.tight_layout()
savefig('Fig03_depth_distribution')

# ─────────────────────────────────────────────────────────────────
#  FIG 04 — Temporal Analysis (4-panel)
# ─────────────────────────────────────────────────────────────────
print('Fig 04 — Temporal Analysis')
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle('Temporal Seismicity Patterns — KPK Region', fontweight='bold')

# Annual count
ax = axes[0,0]
yg = df.groupby('Year').size()
ax.bar(yg.index, yg.values, color=C1, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Year'); ax.set_ylabel('Number of Events')
ax.set_title('(a) Annual Event Count')
ax.tick_params(axis='x', rotation=30)

# Annual mean magnitude
ax = axes[0,1]
ym = df.groupby('Year')['Magnitude'].agg(['mean','std'])
ax.errorbar(ym.index, ym['mean'], yerr=ym['std'], fmt='o-',
            color=C2, linewidth=1.2, markersize=4, capsize=3, capthick=0.8)
ax.set_xlabel('Year'); ax.set_ylabel('Mean Magnitude')
ax.set_title('(b) Annual Mean Magnitude ± 1σ')
ax.tick_params(axis='x', rotation=30)

# Monthly count
ax = axes[1,0]
mg = df.groupby('Month').size()
ax.bar(range(1,13), [mg.get(m,0) for m in range(1,13)],
       color=C3, edgecolor='white', linewidth=0.3)
ax.set_xticks(range(1,13)); ax.set_xticklabels(month_names, rotation=45, ha='right')
ax.set_ylabel('Count'); ax.set_title('(c) Monthly Event Count')

# Hourly count
ax = axes[1,1]
hg = df.groupby('Hour').size()
ax.bar(hg.index, hg.values, color=C4, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Hour (UTC)'); ax.set_ylabel('Count')
ax.set_title('(d) Diurnal Distribution (Hour of Day)')

plt.tight_layout()
savefig('Fig04_temporal_analysis')

# ─────────────────────────────────────────────────────────────────
#  FIG 05 — Gutenberg-Richter Law
# ─────────────────────────────────────────────────────────────────
print('Fig 05 — Gutenberg-Richter')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Gutenberg–Richter Frequency–Magnitude Relation', fontweight='bold')

for ax, (ym_fit, ym_all) in enumerate([(True, False),(False, True)]):
    axi = axes[ax]
    axi.scatter(mags_gr[valid_gr], np.log10(cum_gr[valid_gr]),
                c=C1, s=22, zorder=3, label='Observed log₁₀N')
    # Fit
    fit_line = sl * mags_gr[valid_gr] + ic
    axi.plot(mags_gr[valid_gr], fit_line, '--', color=C2, linewidth=1.5,
             label=f'G-R fit: b={b_value:.3f}')
    axi.set_xlabel('Magnitude (M)'); axi.set_ylabel('log₁₀ (Cumulative N ≥ M)')
    axi.legend()
    axi.text(0.97, 0.95,
             f'b = {b_value:.3f}\na = {ic:.3f}\nr = {rr:.3f}',
             transform=axi.transAxes, ha='right', va='top', fontsize=8,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))
    if ax == 0:
        axi.set_title('(a) Log-Linear Scale')
    else:
        axi.set_yscale('linear')
        axi.set_title('(b) Annotated Fit')

plt.tight_layout()
savefig('Fig05_gutenberg_richter')

# ─────────────────────────────────────────────────────────────────
#  FIG 06 — Magnitude vs Depth Analysis
# ─────────────────────────────────────────────────────────────────
print('Fig 06 — Magnitude vs Depth')
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Magnitude – Depth Relationship', fontweight='bold')

# Scatter coloured by depth category
ax = axes[0]
for cat, col in depth_colors.items():
    sub = df[df['Depth_cat'] == cat]
    ax.scatter(sub['Depth (km)'], sub['Magnitude'], c=col, s=14,
               alpha=0.6, edgecolors='none', label=cat)
sl_md, ic_md, r_md, _, _ = linregress(df['Depth (km)'], df['Magnitude'])
xd = np.linspace(df['Depth (km)'].min(), df['Depth (km)'].max(), 200)
ax.plot(xd, sl_md*xd+ic_md, 'k--', linewidth=1.2,
        label=f'Linear (r={r_md:.3f})')
ax.set_xlabel('Depth (km)'); ax.set_ylabel('Magnitude')
ax.set_title('(a) Scatter by Depth Category')
ax.legend(fontsize=7)

# Boxplot magnitude per depth category
ax = axes[1]
data_bp = [df[df['Depth_cat']==c]['Magnitude'].values for c in ['Shallow','Intermediate','Deep']]
bp = ax.boxplot(data_bp, labels=['Shallow','Interm.','Deep'],
                patch_artist=True, notch=False,
                medianprops=dict(color='black', linewidth=1.5))
for patch, col in zip(bp['boxes'], [C1,C3,C2]):
    patch.set_facecolor(col); patch.set_alpha(0.55)
ax.set_ylabel('Magnitude'); ax.set_title('(b) Magnitude by Depth Class')

# 2D density hexbin
ax = axes[2]
hb = ax.hexbin(df['Depth (km)'], df['Magnitude'], gridsize=20,
               cmap='YlOrRd', mincnt=1)
fig.colorbar(hb, ax=ax, label='Count', shrink=0.8)
ax.set_xlabel('Depth (km)'); ax.set_ylabel('Magnitude')
ax.set_title('(c) 2-D Density Hexplot')

plt.tight_layout()
savefig('Fig06_magnitude_vs_depth')

# ─────────────────────────────────────────────────────────────────
#  FIG 07 — Seismic Energy Analysis
# ─────────────────────────────────────────────────────────────────
print('Fig 07 — Seismic Energy')
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Seismic Energy Analysis (Gutenberg–Richter Proxy)', fontweight='bold')

ax = axes[0]
sc = ax.scatter(df['Magnitude'], df['log10_Energy'], c=df['Depth (km)'],
                cmap=CMAP_S, s=16, alpha=0.7, edgecolors='none')
fig.colorbar(sc, ax=ax, label='Depth (km)', shrink=0.8)
ax.set_xlabel('Magnitude'); ax.set_ylabel('log₁₀ Energy (ergs)')
ax.set_title('(a) Energy vs Magnitude\n(colour = depth)')

ax = axes[1]
ye = df.groupby('Year')['log10_Energy'].sum()
ax.bar(ye.index, ye.values, color=C5, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Year'); ax.set_ylabel('Total log₁₀ Energy')
ax.set_title('(b) Cumulative Annual Energy')
ax.tick_params(axis='x', rotation=30)

ax = axes[2]
me = df.groupby('Month')['log10_Energy'].mean()
ax.bar(range(1,13), [me.get(m,0) for m in range(1,13)],
       color=C6, edgecolor='white', linewidth=0.3)
ax.set_xticks(range(1,13)); ax.set_xticklabels(month_names, rotation=45, ha='right')
ax.set_ylabel('Mean log₁₀ Energy'); ax.set_title('(c) Monthly Mean Energy')

plt.tight_layout()
savefig('Fig07_seismic_energy')

# ─────────────────────────────────────────────────────────────────
#  FIG 08 — Correlation Heatmap
# ─────────────────────────────────────────────────────────────────
print('Fig 08 — Correlation Heatmap')
corr_cols = ['Lat','Lon','Year','Month','Hour','Magnitude','Depth (km)','log10_Energy']
corr = df[corr_cols].corr()
corr.to_csv(f'{OUT}/CSV_13_correlation_matrix.csv')

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
fig.colorbar(im, ax=ax, label='Pearson r', shrink=0.8)
ax.set_xticks(range(len(corr_cols))); ax.set_xticklabels(corr_cols, rotation=45, ha='right')
ax.set_yticks(range(len(corr_cols))); ax.set_yticklabels(corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        v = corr.iloc[i,j]
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                color='white' if abs(v) > 0.55 else 'black')
ax.set_title('Pearson Correlation Matrix — All Variables', fontweight='bold')
plt.tight_layout()
savefig('Fig08_correlation_heatmap')

# ─────────────────────────────────────────────────────────────────
#  FIG 09 — Regression R² Comparison (all models × all targets)
# ─────────────────────────────────────────────────────────────────
print('Fig 09 — R² Comparison')
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Test R² — All Models Across Regression Targets', fontweight='bold')

for idx, tname in enumerate(REG_TARGETS):
    ax = axes[idx]
    mnames = list(ALL_MODELS.keys())
    r2vals = [all_reg[tname][m]['Test_R2'] for m in mnames]
    cols   = [C1 if v == max(r2vals) else (C3 if v >= 0 else C2) for v in r2vals]
    bars   = ax.barh(mnames, r2vals, color=cols, edgecolor='white', linewidth=0.3)
    ax.axvline(0, color='black', linewidth=0.7)
    ax.set_xlabel('R²'); ax.set_xlim(-0.6, 1.1)
    ax.set_title(f'({chr(97+idx)}) {tname}')
    for bar, v in zip(bars, r2vals):
        ax.text(max(v,0)+0.01, bar.get_y()+bar.get_height()/2,
                f'{v:.3f}', va='center', fontsize=6.5)
    ax.invert_yaxis()

plt.tight_layout()
savefig('Fig09_r2_comparison')

# ─────────────────────────────────────────────────────────────────
#  FIG 10 — Predicted vs Actual (best model, all targets)
# ─────────────────────────────────────────────────────────────────
print('Fig 10 — Predicted vs Actual')
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Predicted vs Actual — Best Model per Target', fontweight='bold')

for idx, tname in enumerate(REG_TARGETS):
    bm  = best_reg[tname]
    d   = all_reg[tname][bm]
    yt, yp = d['y_test'], d['y_pred']
    ax  = axes[idx]
    ax.scatter(yt, yp, c=C1, s=18, alpha=0.6, edgecolors='none')
    lims = [min(yt.min(), yp.min())-0.1, max(yt.max(), yp.max())+0.1]
    ax.plot(lims, lims, 'r--', linewidth=1.0, label='1:1 line')
    # Regression line through scatter
    sl_s, ic_s, _, _, _ = linregress(yt, yp)
    xs = np.linspace(lims[0], lims[1], 100)
    ax.plot(xs, sl_s*xs+ic_s, '-', color=C5, linewidth=1.0, alpha=0.8, label='OLS fit')
    ax.set_xlabel(f'Actual {tname}'); ax.set_ylabel(f'Predicted {tname}')
    ax.set_title(f'({chr(97+idx)}) {tname}\n{bm}\nR²={d["Test_R2"]:.3f}  RMSE={d["Test_RMSE"]:.4f}')
    ax.legend(fontsize=7)

plt.tight_layout()
savefig('Fig10_predicted_vs_actual')

# ─────────────────────────────────────────────────────────────────
#  FIG 11 — Residual Analysis (Magnitude best model)
# ─────────────────────────────────────────────────────────────────
print('Fig 11 — Residual Analysis')
bm_mag = best_reg['Magnitude']
dm     = all_reg['Magnitude'][bm_mag]
res    = dm['y_test'] - dm['y_pred']

fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
fig.suptitle(f'Residual Analysis — Magnitude | {bm_mag}', fontweight='bold')

# (a) residuals vs predicted
ax = axes[0]
ax.scatter(dm['y_pred'], res, c=C1, s=14, alpha=0.6, edgecolors='none')
ax.axhline(0, color='red', linewidth=1, linestyle='--')
ax.set_xlabel('Predicted Magnitude'); ax.set_ylabel('Residual')
ax.set_title('(a) Residuals vs Predicted')

# (b) residuals histogram + normal fit
ax = axes[1]
mu, sd = res.mean(), res.std()
ax.hist(res, bins=20, color=C2, edgecolor='white', linewidth=0.3,
        density=True, alpha=0.75)
xn = np.linspace(res.min(), res.max(), 200)
ax.plot(xn, stats.norm.pdf(xn, mu, sd), 'k-', linewidth=1.5, label='Normal fit')
ax.set_xlabel('Residual'); ax.set_ylabel('Density')
ax.set_title(f'(b) Residual Distribution\nμ={mu:.4f}, σ={sd:.4f}')
ax.legend(fontsize=7)

# (c) Q-Q plot
ax = axes[2]
(qt, vt), (sl_q, ic_q, r_q) = probplot(res, dist='norm')
ax.scatter(qt, vt, c=C1, s=12, alpha=0.65, edgecolors='none')
ax.plot(qt, sl_q*np.array(qt)+ic_q, 'r--', linewidth=1)
ax.set_xlabel('Theoretical Quantiles'); ax.set_ylabel('Sample Quantiles')
ax.set_title(f'(c) Q-Q Plot\n(r={r_q:.3f})')

# (d) residuals vs actual
ax = axes[3]
ax.scatter(dm['y_test'], res, c=C4, s=14, alpha=0.6, edgecolors='none')
ax.axhline(0, color='red', linewidth=1, linestyle='--')
ax.set_xlabel('Actual Magnitude'); ax.set_ylabel('Residual')
ax.set_title('(d) Residuals vs Actual')

plt.tight_layout()
savefig('Fig11_residual_analysis')

# ─────────────────────────────────────────────────────────────────
#  FIG 12 — 5-Fold Cross-Validation Boxplots
# ─────────────────────────────────────────────────────────────────
print('Fig 12 — CV Boxplots')
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle('5-Fold Cross-Validation R² — All Targets', fontweight='bold')

for idx, tname in enumerate(REG_TARGETS):
    ax   = axes[idx]
    mnames = list(ALL_MODELS.keys())
    data   = [all_reg[tname][m]['CV_R2_folds'] for m in mnames]
    bp = ax.boxplot(data, labels=[m.replace(' ','\n') for m in mnames],
                    patch_artist=True, notch=False,
                    medianprops=dict(color='black', linewidth=1.5),
                    whiskerprops=dict(linewidth=0.8),
                    capprops=dict(linewidth=0.8))
    for patch, col in zip(bp['boxes'], PAL*2):
        patch.set_facecolor(col); patch.set_alpha(0.55)
    ax.axhline(0, color='grey', linewidth=0.7, linestyle='--')
    ax.set_ylabel('R²')
    ax.set_title(f'({chr(97+idx)}) {tname}')
    ax.tick_params(axis='x', labelsize=6.5)

plt.tight_layout()
savefig('Fig12_cv_boxplots')

# ─────────────────────────────────────────────────────────────────
#  FIG 13 — RMSE Heatmap (models × targets)
# ─────────────────────────────────────────────────────────────────
print('Fig 13 — RMSE Heatmap')
mnames_all = list(ALL_MODELS.keys())
tnames_all = list(REG_TARGETS.keys())
rmse_mat   = np.array([[all_reg[t][m]['Test_RMSE'] for t in tnames_all]
                        for m in mnames_all])
# Normalise per column
rmse_norm = (rmse_mat - rmse_mat.min(0)) / (rmse_mat.max(0) - rmse_mat.min(0) + 1e-9)

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(rmse_norm, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
fig.colorbar(im, ax=ax, label='Normalised RMSE (0=best, 1=worst)', shrink=0.8)
ax.set_xticks(range(len(tnames_all))); ax.set_xticklabels(tnames_all)
ax.set_yticks(range(len(mnames_all))); ax.set_yticklabels(mnames_all)
for mi, mname in enumerate(mnames_all):
    for ti, tname in enumerate(tnames_all):
        raw = rmse_mat[mi, ti]
        col = 'white' if rmse_norm[mi,ti] > 0.6 else 'black'
        ax.text(ti, mi, f'{raw:.4f}', ha='center', va='center', fontsize=7, color=col)
ax.set_title('Test RMSE Heatmap — All Models × All Targets\n(normalised per target column)',
             fontweight='bold')
plt.tight_layout()
savefig('Fig13_rmse_heatmap')

# ─────────────────────────────────────────────────────────────────
#  FIG 14 — Feature Importance (RF vs XGB)
# ─────────────────────────────────────────────────────────────────
print('Fig 14 — Feature Importance')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Feature Importance for Magnitude Prediction', fontweight='bold')

for ax, col_name, label, color in zip(
        axes,
        ['RF_Importance','XGB_Importance'],
        ['Random Forest','XGBoost'],
        [C1, C2]):
    df_sorted = feat_df.sort_values(col_name)
    ax.barh(df_sorted['Feature'], df_sorted[col_name], color=color,
            edgecolor='white', linewidth=0.3)
    ax.set_xlabel('Importance Score')
    ax.set_title(f'({chr(97+list(axes).index(ax))}) {label}')

plt.tight_layout()
savefig('Fig14_feature_importance')

# ─────────────────────────────────────────────────────────────────
#  FIG 15 — SHAP Summary Plot
# ─────────────────────────────────────────────────────────────────
print('Fig 15 — SHAP Summary')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('SHAP Analysis — XGBoost, Magnitude Prediction', fontweight='bold')

# Beeswarm
plt.sca(axes[0])
shap.summary_plot(shap_vals, X_all, feature_names=FEATURES,
                  show=False, plot_type='dot', plot_size=None)
axes[0].set_title('(a) SHAP Beeswarm Plot')

# Bar (mean |SHAP|)
plt.sca(axes[1])
shap.summary_plot(shap_vals, X_all, feature_names=FEATURES,
                  show=False, plot_type='bar', plot_size=None)
axes[1].set_title('(b) Mean |SHAP| Bar Chart')

plt.tight_layout()
savefig('Fig15_shap_summary')

# ─────────────────────────────────────────────────────────────────
#  FIG 16 — Learning Curves (XGBoost — Magnitude)
# ─────────────────────────────────────────────────────────────────
print('Fig 16 — Learning Curves')
xgb_lc = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                            random_state=42, verbosity=0)
train_sizes, tr_sc, val_sc = learning_curve(
    xgb_lc, X_all, y_mag, train_sizes=np.linspace(0.1,1.0,10),
    cv=5, scoring='r2', n_jobs=-1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(train_sizes, tr_sc.mean(1), 'o-', color=C1, linewidth=1.5,
        markersize=5, label='Training R²')
ax.fill_between(train_sizes, tr_sc.mean(1)-tr_sc.std(1),
                tr_sc.mean(1)+tr_sc.std(1), alpha=0.15, color=C1)
ax.plot(train_sizes, val_sc.mean(1), 's-', color=C2, linewidth=1.5,
        markersize=5, label='Validation R²')
ax.fill_between(train_sizes, val_sc.mean(1)-val_sc.std(1),
                val_sc.mean(1)+val_sc.std(1), alpha=0.15, color=C2)
ax.set_xlabel('Training Set Size')
ax.set_ylabel('R²')
ax.set_title('Learning Curves — XGBoost (Magnitude Target)', fontweight='bold')
ax.legend()
plt.tight_layout()
savefig('Fig16_learning_curves')

# ─────────────────────────────────────────────────────────────────
#  FIG 17 — Classification Accuracy Comparison
# ─────────────────────────────────────────────────────────────────
print('Fig 17 — Classification Accuracy')
fig, ax = plt.subplots(figsize=(10, 5))
cnames = list(clf_results.keys())
accs   = [clf_results[m]['Accuracy'] for m in cnames]
cols_c = [C1 if a == max(accs) else C3 for a in accs]
bars   = ax.bar(cnames, accs, color=cols_c, edgecolor='white', linewidth=0.4)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Accuracy')
ax.set_title('Intensity Classification Accuracy — All Models', fontweight='bold')
ax.tick_params(axis='x', rotation=20)
for b, v in zip(bars, accs):
    ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.3f}',
            ha='center', va='bottom', fontsize=8, fontweight='bold')
plt.tight_layout()
savefig('Fig17_classification_accuracy')

# ─────────────────────────────────────────────────────────────────
#  FIG 18 — Confusion Matrix (best classifier)
# ─────────────────────────────────────────────────────────────────
print('Fig 18 — Confusion Matrix')
cm  = confusion_matrix(clf_results[best_clf]['y_test'],
                        clf_results[best_clf]['y_pred'])
cmn = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-9)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f'Confusion Matrix — {best_clf}  '
             f'(Accuracy = {clf_results[best_clf]["Accuracy"]:.3f})', fontweight='bold')

for ax, data, fmt, title in zip(axes, [cm, cmn], ['d', '.2f'],
                                  ['(a) Raw Counts', '(b) Normalised']):
    disp = ConfusionMatrixDisplay(data, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, colorbar=True, cmap='Blues', values_format=fmt)
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=35)

plt.tight_layout()
savefig('Fig18_confusion_matrix')

# ─────────────────────────────────────────────────────────────────
#  FIG 19 — Comprehensive Model Scorecard (grouped bar)
# ─────────────────────────────────────────────────────────────────
print('Fig 19 — Model Scorecard')

sc_models  = list(ALL_MODELS.keys())
sc_metrics = list(REG_TARGETS.keys())
sc_matrix  = np.array([[all_reg[t][m]['Test_R2'] for t in sc_metrics]
                        for m in sc_models])

x     = np.arange(len(sc_models))
width = 0.25
fig, ax = plt.subplots(figsize=(14, 5))
for i, (tname, col) in enumerate(zip(sc_metrics, [C1,C2,C3])):
    ax.bar(x + i*width, sc_matrix[:,i], width, label=tname, color=col,
           edgecolor='white', linewidth=0.3, alpha=0.85)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xticks(x + width)
ax.set_xticklabels(sc_models, rotation=25, ha='right', fontsize=8)
ax.set_ylabel('Test R²')
ax.set_title('Comprehensive R² Scorecard — All Regression Targets', fontweight='bold')
ax.legend()
plt.tight_layout()
savefig('Fig19_model_scorecard')

# ─────────────────────────────────────────────────────────────────
#  FIG 20 — Intensity Class Distribution (detailed)
# ─────────────────────────────────────────────────────────────────
print('Fig 20 — Intensity Distribution')
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Earthquake Intensity Class Distribution', fontweight='bold')

# Pie
ax = axes[0]
ic_counts = df['Intensity'].value_counts()
wedges, texts, autotexts = ax.pie(ic_counts.values, labels=ic_counts.index,
                                   autopct='%1.1f%%', colors=PAL[:len(ic_counts)],
                                   startangle=140, pctdistance=0.82)
for at in autotexts: at.set_fontsize(7.5)
ax.set_title('(a) Proportion')

# Bar by year
ax = axes[1]
intensity_order = ['Micro (<2)','Minor (2–3)','Light (3–4)','Moderate (4–5)','Strong (≥5)']
pivot = df.groupby(['Year','Intensity']).size().unstack(fill_value=0)
for col in intensity_order:
    if col not in pivot.columns: pivot[col] = 0
pivot = pivot[intensity_order]
bottom = np.zeros(len(pivot))
for col, colr in zip(intensity_order, PAL):
    ax.bar(pivot.index, pivot[col], bottom=bottom, color=colr,
           edgecolor='white', linewidth=0.2, label=col, alpha=0.85)
    bottom += pivot[col].values
ax.set_xlabel('Year'); ax.set_ylabel('Count')
ax.set_title('(b) Stacked Annual Intensity')
ax.legend(fontsize=6.5, loc='upper left')
ax.tick_params(axis='x', rotation=35)

# Boxplot magnitude per class
ax = axes[2]
data_ic = [df[df['Intensity']==c]['Magnitude'].values
           for c in intensity_order if c in df['Intensity'].values]
labels_ic = [c for c in intensity_order if c in df['Intensity'].values]
bp = ax.boxplot(data_ic, labels=[l.replace(' ','\n') for l in labels_ic],
                patch_artist=True, notch=False,
                medianprops=dict(color='black', linewidth=1.5))
for patch, col in zip(bp['boxes'], PAL): patch.set_facecolor(col); patch.set_alpha(0.55)
ax.set_ylabel('Magnitude'); ax.set_title('(c) Magnitude per Intensity Class')
ax.tick_params(axis='x', labelsize=7)

plt.tight_layout()
savefig('Fig20_intensity_distribution')

# ─────────────────────────────────────────────────────────────────
#  FIG 21 — Top Epicentre Locations
# ─────────────────────────────────────────────────────────────────
print('Fig 21 — Top Epicentre Locations')
city_stats = (df.dropna(subset=['City'])
                .groupby('City')
                .agg(Count=('Magnitude','count'),
                     Mean_Mag=('Magnitude','mean'),
                     Max_Mag=('Magnitude','max'))
                .sort_values('Count', ascending=False).head(15))
city_stats.to_csv(f'{OUT}/CSV_14_top_epicentres.csv')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Most Active Epicentre Locations — KPK Region', fontweight='bold')

ax = axes[0]
ax.barh(city_stats.index[::-1], city_stats['Count'][::-1],
        color=C1, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Number of Events'); ax.set_title('(a) Event Count (Top 15)')

ax = axes[1]
ax.barh(city_stats.index[::-1], city_stats['Mean_Mag'][::-1],
        color=C2, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Mean Magnitude'); ax.set_title('(b) Mean Magnitude (Top 15)')

plt.tight_layout()
savefig('Fig21_top_epicentres')

# ─────────────────────────────────────────────────────────────────
#  FIG 22 — Taylor Diagram (all models — Magnitude)
# ─────────────────────────────────────────────────────────────────
print('Fig 22 — Taylor Diagram')

def taylor_diagram(ax, ref_std, model_data, model_names, palette):
    """Simplified Taylor diagram on polar axes."""
    theta_max = np.pi / 2
    r_max     = ref_std * 1.6
    r_ticks   = np.linspace(0, r_max, 5)[1:]

    ax.set_theta_direction(-1); ax.set_theta_zero_location('N')
    ax.set_thetamin(0); ax.set_thetamax(90)
    ax.set_rlim(0, r_max)

    # Correlation arcs
    for corr in [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        theta = np.arccos(corr)
        ax.plot([theta, theta], [0, r_max], '--', color='grey',
                linewidth=0.5, alpha=0.5)
        ax.text(theta, r_max*1.02, f'{corr:.2f}', ha='center',
                va='bottom', fontsize=6.5, color='grey')

    # Reference std circle
    circle = plt.Circle((0, 0), ref_std, transform=ax.transData._b,
                         fill=False, color='black', linewidth=1.2, linestyle='-')
    # RMSE arcs
    for rmse_val in np.linspace(0.1, r_max*0.8, 5):
        angles_arc = np.linspace(0, np.pi/2, 100)
        xs = ref_std + rmse_val * np.cos(angles_arc)
        ys = rmse_val * np.sin(angles_arc)
        r_arc   = np.sqrt(xs**2 + ys**2)
        th_arc  = np.arctan2(ys, xs)
        valid   = (r_arc <= r_max) & (th_arc >= 0) & (th_arc <= np.pi/2)
        if valid.any():
            ax.plot(th_arc[valid], r_arc[valid], ':', color='lightcoral',
                    linewidth=0.5, alpha=0.6)

    # Reference point
    ax.scatter([0], [ref_std], s=60, c='black', zorder=5, marker='*')
    ax.text(0.02, ref_std, 'OBS', fontsize=7, va='bottom')

    # Model points
    for (std_m, corr_m), name, col in zip(model_data, model_names, palette):
        theta_m = np.arccos(np.clip(corr_m, -1, 1))
        ax.scatter([theta_m], [std_m], s=45, c=col, zorder=4, alpha=0.85,
                   edgecolors='white', linewidths=0.5)
        ax.text(theta_m+0.02, std_m+0.02, name[:4], fontsize=5.5, alpha=0.9)

    ax.set_xlabel('Standard Deviation', labelpad=15)
    ax.set_title('Taylor Diagram\n(Magnitude)', fontsize=9, fontweight='bold')

y_mag_test_full = all_reg['Magnitude'][list(ALL_MODELS.keys())[0]]['y_test']
ref_std_mag = y_mag_test_full.std()

model_stats = []
for mname in ALL_MODELS:
    d = all_reg['Magnitude'][mname]
    std_pred = d['y_pred'].std()
    corr_val, _ = pearsonr(d['y_test'], d['y_pred'])
    model_stats.append((std_pred, corr_val))

fig = plt.figure(figsize=(8, 7))
ax  = fig.add_subplot(111, projection='polar')
taylor_diagram(ax, ref_std_mag, model_stats, list(ALL_MODELS.keys()), PAL*2)

# Manual legend
handles = [Line2D([0],[0], marker='o', color='w', markerfacecolor=PAL[i%7],
                  markersize=6, label=m)
           for i, m in enumerate(ALL_MODELS.keys())]
handles.insert(0, Line2D([0],[0], marker='*', color='w', markerfacecolor='black',
                           markersize=8, label='Observed'))
fig.legend(handles=handles, loc='lower right', fontsize=6.5,
           bbox_to_anchor=(1.0, 0.05), framealpha=0.85)
plt.tight_layout()
savefig('Fig22_taylor_diagram')

# ─────────────────────────────────────────────────────────────────
#  FIG 23 — Spatial Magnitude Interpolation Heatmap
# ─────────────────────────────────────────────────────────────────
print('Fig 23 — Spatial Heatmap')
from scipy.interpolate import griddata

lon_g = np.linspace(df['Lon'].min()-0.2, df['Lon'].max()+0.2, 120)
lat_g = np.linspace(df['Lat'].min()-0.2, df['Lat'].max()+0.2, 120)
lon_m, lat_m = np.meshgrid(lon_g, lat_g)
mag_interp = griddata((df['Lon'], df['Lat']), df['Magnitude'],
                       (lon_m, lat_m), method='linear')
dep_interp = griddata((df['Lon'], df['Lat']), df['Depth (km)'],
                       (lon_m, lat_m), method='linear')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Spatial Interpolation Maps — KPK Seismicity', fontweight='bold')

for ax, data, cmap, label, title in zip(
        axes,
        [mag_interp, dep_interp],
        ['hot_r', 'Blues'],
        ['Magnitude', 'Depth (km)'],
        ['(a) Magnitude Heatmap', '(b) Depth Heatmap']):
    im = ax.pcolormesh(lon_m, lat_m, data, cmap=cmap, shading='auto')
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)
    ax.scatter(df['Lon'], df['Lat'], c='white', s=6, alpha=0.5, edgecolors='none')
    ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
    ax.set_title(title)

plt.tight_layout()
savefig('Fig23_spatial_heatmap')

# ─────────────────────────────────────────────────────────────────
#  FIG 24 — Error Metrics Radar Chart
# ─────────────────────────────────────────────────────────────────
print('Fig 24 — Radar Chart')

def radar_chart(ax, categories, model_data, model_names, palette):
    N   = len(categories)
    ang = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    ang += ang[:1]
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(categories, fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2,0.4,0.6,0.8,1.0])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0'], fontsize=6)
    for vals, name, col in zip(model_data, model_names, palette):
        v = vals + vals[:1]
        ax.plot(ang, v, linewidth=1.2, color=col, label=name)
        ax.fill(ang, v, alpha=0.08, color=col)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3,1.15), fontsize=6.5)

# Normalise metrics 0-1 (higher = better)
tname_r = 'Magnitude'
cats_r  = ['R²','1-NRMSE','1-NMAE','CV-R²']

def norm_metrics(d_dict):
    r2s   = np.array([d_dict[m]['Test_R2']   for m in ALL_MODELS])
    rmses = np.array([d_dict[m]['Test_RMSE']  for m in ALL_MODELS])
    maes  = np.array([d_dict[m]['Test_MAE']   for m in ALL_MODELS])
    cvr2  = np.array([d_dict[m]['CV_R2_mean'] for m in ALL_MODELS])
    r2n   = (r2s  - r2s.min())  / (r2s.max()  - r2s.min()  + 1e-9)
    rn    = 1 - (rmses - rmses.min()) / (rmses.max() - rmses.min() + 1e-9)
    mn    = 1 - (maes  - maes.min())  / (maes.max()  - maes.min()  + 1e-9)
    cn    = (cvr2  - cvr2.min())  / (cvr2.max()  - cvr2.min()  + 1e-9)
    return list(zip(r2n, rn, mn, cn))

norm_data = norm_metrics(all_reg[tname_r])

fig = plt.figure(figsize=(9, 7))
ax  = fig.add_subplot(111, polar=True)
radar_chart(ax, cats_r, norm_data, list(ALL_MODELS.keys()), PAL*2)
ax.set_title('Normalised Performance Radar — Magnitude Target',
             fontweight='bold', pad=20)
plt.tight_layout()
savefig('Fig24_radar_chart')

# ─────────────────────────────────────────────────────────────────
#  FIG 25 — Cumulative Event Timeline
# ─────────────────────────────────────────────────────────────────
print('Fig 25 — Cumulative Timeline')
df_sorted = df.sort_values('Date_dt')
df_sorted['CumEvents']   = range(1, len(df_sorted)+1)
df_sorted['CumEnergy']   = df_sorted['log10_Energy'].cumsum()

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fig.suptitle('Cumulative Seismicity Timeline — KPK Region (2015–2026)',
             fontweight='bold')

ax = axes[0]
ax.plot(df_sorted['Date_dt'], df_sorted['CumEvents'], color=C1, linewidth=1.5)
ax.set_ylabel('Cumulative Events')
ax.set_title('(a) Cumulative Event Count')
ax.fill_between(df_sorted['Date_dt'], df_sorted['CumEvents'],
                alpha=0.15, color=C1)

ax = axes[1]
ax.plot(df_sorted['Date_dt'], df_sorted['CumEnergy'], color=C2, linewidth=1.5)
ax.set_ylabel('Cumulative log₁₀ Energy')
ax.set_xlabel('Date')
ax.set_title('(b) Cumulative Seismic Energy Release')
ax.fill_between(df_sorted['Date_dt'], df_sorted['CumEnergy'],
                alpha=0.15, color=C2)

plt.tight_layout()
savefig('Fig25_cumulative_timeline')

# =============================================================================
#  FINAL SUMMARY
# =============================================================================
print('\n' + '='*65)
print(' COMPLETE — ALL OUTPUTS SAVED')
print('='*65)

all_files = sorted(os.listdir(OUT))
pdfs = [f for f in all_files if f.endswith('.pdf')]
csvs = [f for f in all_files if f.endswith('.csv')]
txts = [f for f in all_files if f.endswith('.txt')]

print(f'\n📁 Output folder: {OUT}/')
print(f'\n📊 PDF Figures ({len(pdfs)}, 1200 DPI):')
for f in pdfs: print(f'    {f}')
print(f'\n📋 CSV Files ({len(csvs)}):')
for f in csvs: print(f'    {f}')
print(f'\n📝 Text Report ({len(txts)}):')
for f in txts: print(f'    {f}')

print(f'\n✅ Script complete. Total outputs: {len(all_files)} files.')