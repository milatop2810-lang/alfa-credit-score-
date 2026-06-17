import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42
N_SPLITS = 5 

# ======================================================
# ЗАГРУЗКА ДАННЫХ
# ======================================================
TRAIN_PATH = "train_apps.csv"
TEST_PATH = "test_apps.csv"

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ======================================================
# FEATURE ENGINEERING (ИСПРАВЛЕНО)
# ======================================================
def create_features(df, is_train=True, train_df=None):
    df = df.copy()
    
    # Считаем количество пропусков ДО заполнения
    df["missing_features_count"] = df.isnull().sum(axis=1)

    # --------------------------
    # Работа с датой
    # --------------------------
    df["decision_day"] = pd.to_datetime(df["decision_day"], errors="coerce")
    df["decision_year"] = df["decision_day"].dt.year
    df["decision_month"] = df["decision_day"].dt.month
    df["decision_dayofweek"] = df["decision_day"].dt.dayofweek
    df["decision_quarter"] = df["decision_day"].dt.quarter
    df["decision_dayofmonth"] = df["decision_day"].dt.day
    df["is_month_end"] = df["decision_day"].dt.is_month_end.astype(int)

    # --------------------------
    # Кредитные признаки
    # --------------------------
    df["rate_diff"] = df["offered_rate"] - df["cb_rate"]
    df["rate_ratio"] = df["offered_rate"] / (df["cb_rate"] + 1e-6)
    
    df["limit_range"] = df["overdraft_limit_max"] - df["overdraft_limit_min"]
    df["limit_range_ratio"] = df["limit_range"] / (df["overdraft_limit_max"] + 1)
    
    df["max_limit_to_request"] = df["overdraft_limit_max"] / (df["loan_amount_last"] + 1)
    df["min_limit_to_request"] = df["overdraft_limit_min"] / (df["loan_amount_last"] + 1)

    df["potential_interest_max"] = df["overdraft_limit_max"] * df["offered_rate"]
    df["potential_interest_min"] = df["overdraft_limit_min"] * df["offered_rate"]

    # --------------------------
    # Финансовая активность
    # --------------------------
    df["sum_deb_ratio"] = df["sum_deb_ul_30"] / (df["sum_deb_ul_90"] + 1)
    df["cnt_deb_ratio"] = df["cnt_deb_ul_ip_30"] / (df["cnt_deb_ul_ip_90"] + 1)
    df["sum_deb_diff_90_30"] = df["sum_deb_ul_90"] - df["sum_deb_ul_30"]

    # --------------------------
    # Стаж клиента & Интернет-банк
    # --------------------------
    df["years_in_bank"] = df["days_from_authperson_registration"] / 365.25
    df["dashboard_activity"] = df["count_all_corp_dashboard_events"] / 30

    # --------------------------
    # Логарифмы крупных сумм
    # --------------------------
    for col in [
        "loan_amount_last", "overdraft_limit_min", "overdraft_limit_max",
        "sum_deb_ul_90", "sum_deb_ul_30", "sum_deb_investment_90",
        "balance_rur_amt_30_min"
    ]:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(np.clip(df[col], a_min=0, a_max=None))

    # --------------------------
    # Агрегации (Group-By) -> ТЕПЕРЬ ОНИ РАБОТАЮТ
    # --------------------------
    stat_df = df if is_train else train_df 
    
    if stat_df is not None:
        region_mean_loan = stat_df.groupby('fl_adminarea')['loan_amount_last'].mean().to_dict()
        df['region_mean_loan'] = df['fl_adminarea'].map(region_mean_loan)
        df['diff_from_region_mean_loan'] = df['loan_amount_last'] - df['region_mean_loan']
        
        group_mean_rate = stat_df.groupby('db_group_last')['offered_rate'].mean().to_dict()
        df['group_mean_rate'] = df['db_group_last'].map(group_mean_rate)
        df['ratio_to_group_mean_rate'] = df['offered_rate'] / (df['group_mean_rate'] + 1e-6)

    return df

# Применяем фичи правильно
train = create_features(train, is_train=True)
test = create_features(test, is_train=False, train_df=train)

# ======================================================
# ПОДГОТОВКА ДАННЫХ И УДАЛЕНИЕ ШУМА
# ======================================================
TARGET = "target_value"
y = train[TARGET]

# СЮДА добавляй фичи из списка "Bottom", если у них важность ~ 0.0
LOW_IMPORTANCE_COLS = ["is_month_end", "decision_year"]

drop_cols = ["front_id", "target_value", "decision_day"] + LOW_IMPORTANCE_COLS

X = train.drop(columns=drop_cols)
X_test = test.drop(columns=["front_id", "decision_day"] + LOW_IMPORTANCE_COLS, errors="ignore")

# ======================================================
# КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ
# ======================================================
cat_features = []
for col in X.columns:
    if str(X[col].dtype) in ["object", "str", "string"]:
        cat_features.append(col)

for col in cat_features:
    X[col] = X[col].fillna("missing").astype(str)
    X_test[col] = X_test[col].fillna("missing").astype(str)

print("\nCategorical features:", cat_features)

# ======================================================
# КРОСС-ВАЛИДАЦИЯ
# ======================================================
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

oof_preds = np.zeros(len(train))       
test_preds = np.zeros(len(test))       

models = []
feature_importances = np.zeros(len(X.columns))

print("\nStarting K-Fold Training...")

for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
    print(f"\n--- Fold {fold + 1}/{N_SPLITS} ---")
    
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]
    
    model = CatBoostClassifier(
        iterations=3500,               
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=RANDOM_STATE + fold, 
        early_stopping_rounds=250,       
        verbose=500
    )
    
    model.fit(
        X_train, y_train,
        eval_set=(X_valid, y_valid),
        cat_features=cat_features,
        use_best_model=True
    )
    
    models.append(model)
    oof_preds[valid_idx] = model.predict_proba(X_valid)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / N_SPLITS
    feature_importances += model.feature_importances_ / N_SPLITS

# ======================================================
# ОЦЕНКА
# ======================================================
oof_auc = roc_auc_score(y, oof_preds)
print("\n" + "=" * 50)
print(f"OOF ROC-AUC: {round(oof_auc, 6)}")
print("=" * 50)

# ======================================================
# ВАЖНОСТЬ ПРИЗНАКОВ (АНАЛИЗ ШУМА)
# ======================================================
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": feature_importances
}).sort_values("importance", ascending=False)

print("\nTop 15 Features (Самые полезные):")
print(importance_df.head(15))

print("\nBottom 15 Features (Кандидаты на удаление):")
print(importance_df.tail(15)) # <--- СМОТРИ СЮДА ПОСЛЕ ЗАПУСКА!

# ======================================================
# СОХРАНЕНИЕ
# ======================================================
submission = pd.DataFrame({
    "front_id": test["front_id"],
    "target_value": test_preds
})
submission.to_csv("submission_kfold.csv", index=False)
print("\nsubmission_kfold.csv saved")