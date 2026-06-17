from pathlib import Path
import gc
import re

import numpy as np
import pandas as pd
import polars as pl

from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier, early_stopping, log_evaluation


DATA_DIR = Path("data")

TRAIN_PARQUET = str(DATA_DIR / "train_data*.parquet")
TEST_PARQUET = str(DATA_DIR / "test_data*.parquet")

TRAIN_TARGET_PATH = DATA_DIR / "train_target.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"

# Новое имя, чтобы код не брал старые тяжёлые признаки v2
TRAIN_FEATURES_PATH = DATA_DIR / "train_features_v3.parquet"
TEST_FEATURES_PATH = DATA_DIR / "test_features_v3.parquet"

SUBMISSION_PATH = "submission_lgbm_v3.csv"

RANDOM_STATE = 42

# Если памяти всё равно не хватит, поставь False.
# Тогда финальная модель НЕ будет переобучаться на всём train,
# а для test будет использована модель с validation.
TRAIN_FINAL_ON_FULL = True


def collect_lazy(lazy_df: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lazy_df.collect(engine="streaming")
    except TypeError:
        return lazy_df.collect(streaming=True)


def sort_paym_columns(columns: list[str]) -> list[str]:
    def get_number(col: str) -> int:
        match = re.search(r"enc_paym_(\d+)", col)
        if match:
            return int(match.group(1))
        return 10_000

    paym_cols = [c for c in columns if c.startswith("enc_paym_")]
    return sorted(paym_cols, key=get_number)


def add_row_level_features(lf: pl.LazyFrame, columns: list[str]) -> tuple[pl.LazyFrame, list[str]]:
    added_cols = []
    exprs = []

    paym_cols = sort_paym_columns(columns)

    if paym_cols:
        exprs.extend(
            [
                pl.sum_horizontal([pl.col(c).cast(pl.Int16) for c in paym_cols]).alias("paym_sum_status"),
                pl.max_horizontal([pl.col(c).cast(pl.Int16) for c in paym_cols]).alias("paym_max_status"),
                pl.sum_horizontal([(pl.col(c) > 0).cast(pl.Int16) for c in paym_cols]).alias("paym_nonzero_months"),
                pl.sum_horizontal([(pl.col(c) >= 2).cast(pl.Int16) for c in paym_cols]).alias("paym_2plus_months"),
            ]
        )

        added_cols.extend(
            [
                "paym_sum_status",
                "paym_max_status",
                "paym_nonzero_months",
                "paym_2plus_months",
            ]
        )

        for window in [3, 6, 12]:
            current_cols = paym_cols[:window]

            if len(current_cols) > 0:
                max_name = f"paym_window_{window}_max"
                sum_name = f"paym_window_{window}_sum"
                nonzero_name = f"paym_window_{window}_nonzero"

                exprs.extend(
                    [
                        pl.max_horizontal([pl.col(c).cast(pl.Int16) for c in current_cols]).alias(max_name),
                        pl.sum_horizontal([pl.col(c).cast(pl.Int16) for c in current_cols]).alias(sum_name),
                        pl.sum_horizontal([(pl.col(c) > 0).cast(pl.Int16) for c in current_cols]).alias(nonzero_name),
                    ]
                )

                added_cols.extend([max_name, sum_name, nonzero_name])

    risk_keywords = [
        "overdue",
        "over2limit",
        "maxover2limit",
        "loans5",
        "loans530",
        "loans3060",
        "loans6090",
        "loans90",
        "util",
    ]

    risk_cols = [
        c for c in columns
        if c not in ["id", "rn"]
        and not c.startswith("is_zero")
        and any(keyword in c for keyword in risk_keywords)
    ]

    if risk_cols:
        exprs.extend(
            [
                pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in risk_cols]).alias("risk_score_row"),
                pl.max_horizontal([pl.col(c).cast(pl.Int32) for c in risk_cols]).alias("risk_max_row"),
            ]
        )

        added_cols.extend(["risk_score_row", "risk_max_row"])

    if exprs:
        lf = lf.with_columns(exprs)

    return lf, added_cols


def make_features(parquet_path: str, output_path: Path) -> pl.DataFrame:
    if output_path.exists():
        print(f"Загружаю готовые признаки: {output_path}")
        return pl.read_parquet(output_path)

    print(f"Считаю признаки из: {parquet_path}")

    lf = pl.scan_parquet(parquet_path)
    columns = lf.collect_schema().names()

    id_col = "id"
    rn_col = "rn"

    lf, added_row_cols = add_row_level_features(lf, columns)

    original_feature_cols = [c for c in columns if c not in [id_col, rn_col]]
    feature_cols = original_feature_cols + added_row_cols

    agg_exprs = [
        pl.len().alias("credit_count"),
        pl.col(rn_col).max().alias("rn_max"),
        pl.col(rn_col).mean().alias("rn_mean"),
    ]

    for col in feature_cols:
        agg_exprs.extend(
            [
                pl.col(col).mean().alias(f"{col}_mean"),
                pl.col(col).max().alias(f"{col}_max"),
                pl.col(col).sort_by(rn_col).last().alias(f"{col}_last"),
            ]
        )

    features_lazy = (
        lf
        .group_by(id_col)
        .agg(agg_exprs)
    )

    # Добавляем только самые полезные delta-признаки:
    # как последний кредит отличается от среднего состояния клиента.
    delta_cols = [
        c for c in feature_cols
        if c.startswith("pre_loans")
        or c.startswith("pre_util")
        or c.startswith("pre_over")
        or c.startswith("pre_maxover")
        or c.startswith("paym_")
        or c.startswith("risk_")
    ]

    delta_exprs = []

    for col in delta_cols:
        mean_col = f"{col}_mean"
        last_col = f"{col}_last"

        delta_exprs.append(
            (pl.col(last_col) - pl.col(mean_col)).alias(f"{col}_last_minus_mean")
        )

    if delta_exprs:
        features_lazy = features_lazy.with_columns(delta_exprs)

    features_lazy = (
        features_lazy
        .fill_null(0)
        .with_columns(pl.all().exclude(id_col).cast(pl.Float32))
        .with_columns(pl.all().exclude(id_col).fill_nan(0))
    )

    features = collect_lazy(features_lazy)

    print(f"Готово. Размер признаков: {features.shape}")

    features.write_parquet(output_path)

    return features


def make_lgbm_model(n_estimators: int, scale_pos_weight: float) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.025,
        num_leaves=96,
        max_depth=-1,
        min_child_samples=250,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=8.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def to_numpy_float32(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    arr = df.select(columns).to_numpy()
    arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def main():
    print("Шаг 1. Создание признаков")

    train_features = make_features(TRAIN_PARQUET, TRAIN_FEATURES_PATH)
    test_features = make_features(TEST_PARQUET, TEST_FEATURES_PATH)

    print("Шаг 2. Загрузка target")

    target = pl.read_csv(TRAIN_TARGET_PATH).with_columns(
        [
            pl.col("id").cast(pl.Int64),
            pl.col("flag").cast(pl.Int8),
        ]
    )

    train_df = (
        target
        .join(train_features, on="id", how="left")
        .fill_null(0)
    )

    del train_features
    gc.collect()

    print(f"Размер train после объединения: {train_df.shape}")

    print("Шаг 3. Подготовка train/valid без полного перевода в pandas")

    feature_columns = [c for c in train_df.columns if c not in ["id", "flag"]]

    ids = train_df.select("id").to_numpy().ravel()
    split_value = np.quantile(ids, 0.8)

    train_part = train_df.filter(pl.col("id") < split_value)
    valid_part = train_df.filter(pl.col("id") >= split_value)

    print(f"Train part: {train_part.shape}")
    print(f"Valid part: {valid_part.shape}")

    X_train = to_numpy_float32(train_part, feature_columns)
    y_train = train_part.select("flag").to_numpy().ravel().astype(np.int8)

    X_valid = to_numpy_float32(valid_part, feature_columns)
    y_valid = valid_part.select("flag").to_numpy().ravel().astype(np.int8)

    del train_part, valid_part
    gc.collect()

    print(f"X_train: {X_train.shape}, X_valid: {X_valid.shape}")

    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    scale_pos_weight = neg_count / max(pos_count, 1)

    print(f"Доля дефолта в train: {y_train.mean():.5f}")
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")

    print("Шаг 4. Обучение LightGBM на train и проверка на valid")

    model = make_lgbm_model(
        n_estimators=2500,
        scale_pos_weight=scale_pos_weight
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            early_stopping(stopping_rounds=120),
            log_evaluation(period=50),
        ],
    )

    valid_pred = model.predict_proba(X_valid)[:, 1]
    auc = roc_auc_score(y_valid, valid_pred)

    print(f"Validation ROC-AUC: {auc:.6f}")

    best_iteration = model.best_iteration_

    if best_iteration is None:
        best_iteration = 1000

    print(f"Лучшая итерация: {best_iteration}")

    del X_train, y_train, X_valid, y_valid, valid_pred
    gc.collect()

    if TRAIN_FINAL_ON_FULL:
        print("Шаг 5. Обучение финальной модели на всём train")

        y_full = train_df.select("flag").to_numpy().ravel().astype(np.int8)

        full_pos_count = y_full.sum()
        full_neg_count = len(y_full) - full_pos_count
        full_scale_pos_weight = full_neg_count / max(full_pos_count, 1)

        X_full = to_numpy_float32(train_df, feature_columns)

        del train_df
        gc.collect()

        final_model = make_lgbm_model(
            n_estimators=best_iteration,
            scale_pos_weight=full_scale_pos_weight
        )

        final_model.fit(X_full, y_full)

        del X_full, y_full
        gc.collect()

    else:
        print("Шаг 5. Финальное обучение пропущено, используется validation-модель")
        final_model = model

        del train_df
        gc.collect()

    print("Шаг 6. Подготовка test и submission")

    sample_submission = pl.read_csv(SAMPLE_SUBMISSION_PATH).with_columns(
        pl.col("id").cast(pl.Int64)
    )

    test_df = (
        sample_submission.select("id")
        .join(test_features, on="id", how="left")
        .fill_null(0)
    )

    del test_features
    gc.collect()

    missing_cols = [col for col in feature_columns if col not in test_df.columns]

    if missing_cols:
        print(f"В test отсутствует признаков: {len(missing_cols)}. Заполняю нулями.")

        test_df = test_df.with_columns(
            [
                pl.lit(0.0).cast(pl.Float32).alias(col)
                for col in missing_cols
            ]
        )

    X_test = to_numpy_float32(test_df, feature_columns)

    test_pred = final_model.predict_proba(X_test)[:, 1]
    test_pred = np.clip(test_pred, 0, 1)

    submission = pd.DataFrame(
        {
            "id": sample_submission["id"].to_numpy(),
            "flag": test_pred,
        }
    )

    submission.to_csv(
        SUBMISSION_PATH,
        index=False,
        float_format="%.6f"
    )

    size_mb = Path(SUBMISSION_PATH).stat().st_size / 1024 / 1024

    print(f"Сабмит сохранён: {SUBMISSION_PATH}")
    print(f"Размер файла: {size_mb:.2f} МБ")
    print(submission.head())


if __name__ == "__main__":
    main()