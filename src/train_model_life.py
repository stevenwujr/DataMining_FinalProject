"""訓練 app 使用的最終模型：Model B（66 特徵）＋ 生活機能（17 特徵）＝ 83 特徵。

輸出：
1. models/xgb_rent_model_life.joblib     全部可用資料訓練之 XGBoost + 80% 合理區間分位數 + 生活機能參考分布
2. data/processed/road_life_stats.csv    各路段沿線成交物件的生活機能統計（中位數供模型輸入，P10/P90 供畫面顯示範圍）

前置：先執行 src/train_model_b.py（產生 road_coords.csv）與 src/life_features.py（產生 rentals_life_features.csv）。

用法（在專案根目錄）：
    python src/train_model_life.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from life_features import FEAT_OUT, LIFE_COLS  # noqa: E402
from train_model_b import (  # noqa: E402
    CAT_COLS, INTERVAL, MIN_DISTRICT_N, NUM_COLS, SEED, TEST_QUARTER, extract_road,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL_OUT = ROOT / "models" / "xgb_rent_model_life.joblib"
ROAD_LIFE_OUT = PROC / "road_life_stats.csv"
MODEL_NUM = NUM_COLS + LIFE_COLS
# 畫面顯示「沿線範圍」用到的欄位
RANGE_COLS = ["life_conv_dist_m", "life_super_dist_m", "life_market_dist_m", "life_score_500m",
              "life_food_500m", "life_pharm_500m", "life_bank_500m"]


def make_pipe() -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), CAT_COLS),
        ("num", SimpleImputer(strategy="median", add_indicator=True), MODEL_NUM),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ("prep", prep),
        ("model", XGBRegressor(
            n_estimators=800, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=SEED,
        )),
    ])


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(PROC / "rentals_features.csv", encoding="utf-8-sig", parse_dates=["租賃日期"])
    life = pd.read_csv(FEAT_OUT, encoding="utf-8-sig")
    df = df.merge(life, on="編號", how="left", validate="one_to_one")
    assert df[LIFE_COLS].notna().all().all(), "生活機能特徵有缺值，請先重跑 src/life_features.py"

    # 1. 路段生活機能統計表
    df["路段"] = df["土地位置建物門牌"].map(extract_road)
    g = df[df["路段"] != ""].groupby(["縣市", "鄉鎮市區", "路段"])
    med = g[LIFE_COLS].median()
    p10 = g[RANGE_COLS].quantile(0.10).add_suffix("_p10")
    p90 = g[RANGE_COLS].quantile(0.90).add_suffix("_p90")
    road_life = pd.concat([g.size().rename("筆數"), med, p10, p90], axis=1).round(2).reset_index()
    road_life.to_csv(ROAD_LIFE_OUT, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(road_life):,} roads -> {ROAD_LIFE_OUT.relative_to(ROOT).as_posix()}", flush=True)

    # 2. 訓練資料（與 train_model_b.py 相同的前處理）
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    usable = df["極端每坪月租"] == 0
    is_test = df["租賃季"] == TEST_QUARTER
    train = df[usable & ~is_test].reset_index(drop=True)
    test = df[usable & is_test].reset_index(drop=True)
    cols = CAT_COLS + MODEL_NUM

    # 3. 5-fold OOF 合理區間分位數 + 2026Q3 測試集評估
    kf = KFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_pipe(), train[cols], train["log每坪月租"], cv=kf, n_jobs=1)
    q = (train["log每坪月租"] - oof).groupby(train["出租型態"]).quantile(list(INTERVAL)).unstack()

    pipe = make_pipe().fit(train[cols], train["log每坪月租"])
    p_te = pipe.predict(test[cols])
    pred, y = np.exp(p_te) * test["坪數"].to_numpy(), test["月租金"].to_numpy()
    mae, mape, r2 = mean_absolute_error(y, pred), mean_absolute_percentage_error(y, pred), r2_score(y, pred)
    lo = p_te + test["出租型態"].map(q[INTERVAL[0]]).to_numpy()
    hi = p_te + test["出租型態"].map(q[INTERVAL[1]]).to_numpy()
    cov = float(((test["log每坪月租"] >= lo) & (test["log每坪月租"] <= hi)).mean())
    print(f"[EVAL 2026Q3] MAE={mae:,.0f} 元 | MAPE={mape:.2%} | R²={r2:.4f} | 80% 區間覆蓋率={cov:.1%}", flush=True)

    # 4. 生活機能參考分布（畫面上「優於 N% 物件」與等級用）
    pct = np.linspace(0, 100, 101)
    life_ref = {c: np.percentile(df[c].to_numpy(float), pct) for c in
                ["life_score_500m", "life_food_500m", "life_pharm_500m", "life_bank_500m"]}

    # 5. 全部可用資料重新訓練並存檔
    all_ok = df[usable].reset_index(drop=True)
    final = make_pipe().fit(all_ok[cols], all_ok["log每坪月租"])
    joblib.dump({
        "pipeline": final,
        "interval_log_quantiles": q,
        "cat_cols": CAT_COLS,
        "num_cols": MODEL_NUM,
        "life_cols": LIFE_COLS,
        "life_ref": life_ref,
        "model_name": "XGBoost_Model_B_Life",
        "test_metrics": {"mae": mae, "mape": mape, "r2": r2, "coverage": cov},
    }, MODEL_OUT)
    print(f"[OK] Saved {MODEL_OUT.relative_to(ROOT).as_posix()} ({len(all_ok):,} rows, {len(cols)} 特徵, "
          f"{time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
