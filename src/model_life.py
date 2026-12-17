"""實驗：在 Model B（交通／醫療／學區空間特徵）上加入生活機能特徵，比較預測效能。

輸入：
    data/processed/rentals_features.csv
    data/processed/rentals_life_features.csv（由 src/life_features.py 產生）
輸出：
    reports/model_life_results.txt

用法（在專案根目錄）：
    python src/model_life.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from life_features import LIFE_COLS  # noqa: E402
from train_model_b import CAT_COLS, MIN_DISTRICT_N, NUM_COLS, SEED, TEST_QUARTER  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "model_life_results.txt"
WF_QUARTERS = ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]

LIFE_COMPACT = ["life_conv_dist_m", "life_conv_500m", "life_food_500m",
                "life_diversity_500m", "life_score_500m"]
FEATURE_SETS = {
    "B. Model B（現行）": NUM_COLS,
    "L1. B + 生活機能精簡（5）": NUM_COLS + LIFE_COMPACT,
    f"L2. B + 生活機能完整（{len(LIFE_COLS)}）": NUM_COLS + LIFE_COLS,
}

lines: list[str] = []


def log(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


def make_pipe(num_cols: list[str], model_type: str) -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), CAT_COLS),
        ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ], verbose_feature_names_out=False)
    if model_type == "XGBoost":
        mdl = XGBRegressor(
            n_estimators=800, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=SEED,
        )
    else:
        mdl = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.4,
                                    n_jobs=-1, random_state=SEED)
    return Pipeline([("prep", prep), ("model", mdl)])


def evaluate(pipe: Pipeline, train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> dict:
    pipe.fit(train[CAT_COLS + cols], train["log每坪月租"])
    pred = np.exp(pipe.predict(test[CAT_COLS + cols])) * test["坪數"].to_numpy()
    y = test["月租金"].to_numpy()
    return {
        "MAE": mean_absolute_error(y, pred),
        "MAPE": mean_absolute_percentage_error(y, pred),
        "R2": r2_score(y, pred),
        "Bias": float(np.median((pred - y) / y)),
    }


def load() -> pd.DataFrame:
    df = pd.read_csv(PROC / "rentals_features.csv", encoding="utf-8-sig", parse_dates=["租賃日期"])
    life = pd.read_csv(PROC / "rentals_life_features.csv", encoding="utf-8-sig")
    df = df.merge(life, on="編號", how="left", validate="one_to_one")
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    counts = df["行政區"].value_counts()
    df.loc[df["行政區"].isin(counts[counts < MIN_DISTRICT_N].index), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    return df[df["極端每坪月租"] == 0].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    df = load()
    train = df[df["租賃季"] != TEST_QUARTER]
    test = df[df["租賃季"] == TEST_QUARTER]
    log(f"訓練集 {len(train):,} 筆／測試集 {len(test):,} 筆（{TEST_QUARTER}）")
    log("生活機能 POI：OpenStreetMap（便利商店、超市、傳統市場、餐飲、藥局、銀行）")

    log("\n== 生活機能特徵與每坪月租的 Spearman 相關（全部資料） ==")
    for c in LIFE_COMPACT:
        log(f"  {c:24s} {df[c].corr(df['log每坪月租'], method='spearman'):+.3f}")

    log(f"\n== 1. {TEST_QUARTER} 測試集比較 ==")
    rows = []
    for name, cols in FEATURE_SETS.items():
        for m in ("XGBoost", "Random Forest"):
            t = time.time()
            r = evaluate(make_pipe(cols, m), train, test, cols)
            rows.append({"特徵組": name, "模型": m, **r})
            log(f"  {name:22s} | {m:13s} | MAE {r['MAE']:6,.0f} 元 | MAPE {r['MAPE']:.2%} | "
                f"R² {r['R2']:.4f} | Bias {r['Bias']:+.2%} ({time.time() - t:.0f}s)")

    log(f"\n== 2. 季度滾動驗證（Walk-Forward：{', '.join(WF_QUARTERS)}；XGBoost） ==")
    for name, cols in FEATURE_SETS.items():
        rs = []
        for q in WF_QUARTERS:
            tr = df[df["租賃季"] < q]
            te = df[df["租賃季"] == q]
            rs.append(evaluate(make_pipe(cols, "XGBoost"), tr, te, cols))
        mapes = [r["MAPE"] for r in rs]
        log(f"  {name:22s} | WF MAPE {np.mean(mapes):.2%}（各季 {' / '.join(f'{m:.2%}' for m in mapes)}）"
            f" | WF MAE {np.mean([r['MAE'] for r in rs]):,.0f} 元 | WF R² {np.mean([r['R2'] for r in rs]):.4f}")

    log("\n== 3. SHAP：生活機能特徵重要性（XGBoost，L2 完整版，測試集抽 3,000 筆；log 尺度 ×100 ≈ %） ==")
    import shap
    cols = FEATURE_SETS[list(FEATURE_SETS)[2]]
    pipe = make_pipe(cols, "XGBoost").fit(train[CAT_COLS + cols], train["log每坪月租"])
    sample = test.sample(min(3000, len(test)), random_state=SEED)
    Xt = pipe.named_steps["prep"].transform(sample[CAT_COLS + cols])
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    sv = pd.DataFrame(shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt), columns=names)
    imp = (sv.abs().mean() * 100).sort_values(ascending=False)
    rank = {n: i + 1 for i, n in enumerate(imp.index)}
    for c in LIFE_COLS:
        log(f"  {c:24s} 平均影響 ±{imp[c]:.2f}%（全部 {len(imp)} 個特徵中第 {rank[c]} 名）")
    log(f"  生活機能合計            ±{(sv[LIFE_COLS].sum(axis=1).abs().mean() * 100):.2f}%")
    log("\n  便利商店最近距離分組平均 SHAP（exp−1）：")
    cut = pd.cut(sample["life_conv_dist_m"].to_numpy(), [-1, 100, 200, 300, 500, 1000, 3001])
    g = sv["life_conv_dist_m"].groupby(cut, observed=True).agg(["mean", "size"])
    log("  " + " | ".join(f"{iv}: {(np.exp(m) - 1) * 100:+.2f}% (n={n})" for iv, (m, n) in g.iterrows()))

    log(f"\n總耗時 {time.time() - t0:.0f}s")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
