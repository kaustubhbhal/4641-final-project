import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import ParameterGrid
from datasplit import data_loader, time_series_cv_splits

print("XGBoost Model")

X_train, y_train, X_test, y_test = data_loader()

# baseline XGboost without parameter tuning
baseline = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
baseline.fit(X_train, y_train)
baseline_preds = baseline.predict(X_test)

print(f"Baseline XGBoost MAE:  {mean_absolute_error(y_test, baseline_preds):.4f}")
print(f"Baseline XGBoost RMSE: {root_mean_squared_error(y_test, baseline_preds):.4f}")

# same grid search using TSCV as random forest
param_grid = {
    'n_estimators':    [100, 200, 300],
    'learning_rate':   [0.01, 0.1, 0.3],
    'max_depth':       [3, 6, 9],
    'subsample':       [0.8, 1.0],
    'colsample_bytree':[0.8, 1.0],
}

configs = list(ParameterGrid(param_grid))
print(f"running hyperparameter grid search")

best_cv_rmse, best_params = float('inf'), None

for params in configs:
    cv_rmses = []
    for X_tr, y_tr, X_te, y_te, _ in time_series_cv_splits(start_train_end=2016, n_splits=7):
        m = XGBRegressor(**params, random_state=42, n_jobs=-1, verbosity=0)
        m.fit(X_tr, y_tr)
        cv_rmses.append(root_mean_squared_error(y_te, m.predict(X_te)))
    mean_rmse = np.mean(cv_rmses)
    if mean_rmse < best_cv_rmse:
        best_cv_rmse = mean_rmse
        best_params  = params

print(f"best XGBoost params: {best_params}")
print(f"best XGBoost CV Mean RMSE: {best_cv_rmse:.4f}")

# refit on full training data, evaluate on test set
best_model = XGBRegressor(**best_params, random_state=42, n_jobs=-1, verbosity=0)
best_model.fit(X_train, y_train)
best_preds = best_model.predict(X_test)
best_mae  = mean_absolute_error(y_test, best_preds)
best_rmse = root_mean_squared_error(y_test, best_preds)
print(f"Best params XGboost test MAE:  {best_mae:.4f}")
print(f"Best params XGboost test RMSE: {best_rmse:.4f}")

# walk forward cross validation
cv_maes, cv_rmses = [], []
for X_tr, y_tr, X_te, y_te, test_year in time_series_cv_splits(start_train_end=2016, n_splits=7):
    m = XGBRegressor(**best_params, random_state=42, n_jobs=-1, verbosity=0)
    m.fit(X_tr, y_tr)
    p = m.predict(X_te)
    mae  = mean_absolute_error(y_te, p)
    rmse = root_mean_squared_error(y_te, p)
    cv_maes.append(mae)
    cv_rmses.append(rmse)
    print(f"Test year {test_year}:  MAE={mae:.4f}  RMSE={rmse:.4f}")

print(f"CV mean MAE:  {np.mean(cv_maes):.4f} ± {np.std(cv_maes):.4f}")
print(f"CV mean RMSE: {np.mean(cv_rmses):.4f} ± {np.std(cv_rmses):.4f}")

# ablation study for instructors
print("XGBoost no instructor features")
X_tr_a, y_tr_a, X_te_a, y_te_a = data_loader(ablation='no_instructor')
abl_model = XGBRegressor(**best_params, random_state=42, n_jobs=-1, verbosity=0)
abl_model.fit(X_tr_a, y_tr_a)
abl_preds = abl_model.predict(X_te_a)
print(f"MAE:  {mean_absolute_error(y_te_a, abl_preds):.4f}")
print(f"RMSE: {root_mean_squared_error(y_te_a, abl_preds):.4f}")
print(f"RMSE vs full model: "
      f"{root_mean_squared_error(y_te_a, abl_preds) - best_rmse:+.4f}")

# plotting for paper
feature_names = X_train.columns.tolist()
importances   = best_model.feature_importances_
order         = np.argsort(importances)[::-1]
top_n         = min(10, len(feature_names))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("XGBoost – DFW % Prediction", fontsize=14, fontweight='bold')

# predicted vs actual
axes[0].scatter(y_test, best_preds, alpha=0.3, s=8, color='darkorange')
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
axes[0].plot(lims, lims, 'r--', lw=1.5, label='Perfect prediction')
axes[0].set_xlabel("Actual DFW %")
axes[0].set_ylabel("Predicted DFW %")
axes[0].set_title(f"Predicted vs Actual\nMAE={best_mae:.3f}  RMSE={best_rmse:.3f}")
axes[0].legend(fontsize=8)

# error distribution
errors = y_test.values - best_preds
axes[1].hist(errors, bins=60, color='darkorange', edgecolor='white')
axes[1].axvline(0, color='red', linestyle='--', lw=1.5)
axes[1].set_xlabel("Error (Actual − Predicted)")
axes[1].set_ylabel("Count")
axes[1].set_title("Prediction Error Distribution")

# feature importance using information gain
axes[2].barh(
    [feature_names[i] for i in order[:top_n]][::-1],
    importances[order[:top_n]][::-1],
    color='darkorange',
)
axes[2].set_xlabel("Feature Importance (gain)")
axes[2].set_title("Top Feature Importances")

plt.tight_layout()
plt.savefig("xgb_results.png", dpi=150)
plt.close()