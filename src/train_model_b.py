"""訓練最終採用之 Model B（+ 交通／醫療／學區＆交互特徵，66 特徵）並輸出供 Streamlit Demo 使用之檔案：
1. models/xgb_rent_model_b.joblib      全部可用資料訓練之 Model B XGBoost + 5-fold OOF 80% 合理區間分位數
2. data/processed/road_coords.csv      雙北各行政區常見路段座標對照表（供 Demo 離線即時定位用）

用法（在專案根目錄）：
    python src/train_model_b.py
"""
from __future__ import annotations

import re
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

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

TEST_QUARTER = "2026Q3"
MIN_DISTRICT_N = 30
SEED = 42
INTERVAL = (0.10, 0.90)

CAT_COLS = ["行政區", "出租型態", "建物型態", "租賃住宅服務"]
BASE_NUM = [
    "坪數", "屋齡", "樓層", "總樓層數", "樓層比", "房", "廳", "衛",
    "有隔間", "有管理組織", "附傢俱", "有電梯", "有管理員",
    "設備數", "設備_冷氣", "設備_熱水器", "設備_洗衣機", "設備_冰箱", "設備_網路", "設備_有線電視", "設備_瓦斯",
    "租期月數", "月份序",
    "續租", "多人共同承租", "租金含管理費", "租金含稅", "含增建或未登記", "僅租部分面積",
    "社會住宅包租代管", "面積含車位",
]
POI_NUM = [
    "mrt_walk_dist_m", "mrt_dist_clipped", "mrt_core_350m", "mrt_sub_700m",
    "mrt_count_800m", "mrt_nearest_is_interchange", "tra_dist_clipped",
    "hsr_dist_m", "hsr_core_500m", "hsr_commute_2km", "hsr_weighted_access",
    "hosp_dist_m", "hosp_donut_penalty", "hosp_golden_ring", "hosp_teaching_corridor",
    "med_center_dist_clipped", "med_center_golden_ring",
    "top_elem_dist_clipped", "top_elem_noise_100m", "top_elem_golden_ring",
    "top_jh_dist_clipped", "in_top_jh_zone", "top_hs_dist_clipped",
    "univ_dist_clipped", "univ_core_500m", "univ_ring_1000m",
    "feat_jh_arbitrage", "feat_elem_family", "feat_nurse_quality",
    "feat_student_micro", "feat_mrt_small_unit",
]
NUM_COLS = BASE_NUM + POI_NUM

FW_TO_HW = str.maketrans("０１２３４５６７８９　", "0123456789 ")
ROAD_RX = re.compile(r"(?:臺北市|新北市)[^\s區]+區(.+?(?:(?:路|街|大道)(?:[一二三四五六七八九十1-9]+段)?))")


def extract_road(addr: str) -> str:
    s = str(addr).translate(FW_TO_HW).replace(" ", "")
    m = ROAD_RX.search(s)
    return m.group(1) if m else ""


def make_pipe() -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), CAT_COLS),
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_COLS),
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
    MODEL_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(PROC / "rentals_features.csv", encoding="utf-8-sig", parse_dates=["租賃日期"])

    # 1. 建立離線路段座標對照表（供 Streamlit Demo 快速選擇路段）
    df["路段"] = df["土地位置建物門牌"].map(extract_road)
    valid_road = df[df["路段"] != ""]
    road_tbl = (
        valid_road.groupby(["縣市", "鄉鎮市區", "路段"])
        .agg(
            筆數=("x_3826", "size"),
            x_3826=("x_3826", "median"),
            y_3826=("y_3826", "median"),
            lon=("lon", "median"),
            lat=("lat", "median"),
        )
        .reset_index()
        .sort_values(["縣市", "鄉鎮市區", "筆數"], ascending=[True, True, False])
    )
    road_tbl["x_3826"] = road_tbl["x_3826"].round(2)
    road_tbl["y_3826"] = road_tbl["y_3826"].round(2)
    road_tbl["lon"] = road_tbl["lon"].round(6)
    road_tbl["lat"] = road_tbl["lat"].round(6)
    road_out = PROC / "road_coords.csv"
    road_tbl.to_csv(road_out, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(road_tbl):,} roads -> {road_out.relative_to(ROOT).as_posix()}", flush=True)

    # 2. 準備 Model B 訓練資料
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

    # 3. 5-fold OOF 計算 80% 合理區間分位數，並驗證測試集覆蓋率
    kf = KFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_pipe(), train[CAT_COLS + NUM_COLS], train["log每坪月租"], cv=kf, n_jobs=1)
    resid = (train["log每坪月租"] - oof).groupby(train["出租型態"])
    q = resid.quantile(list(INTERVAL)).unstack()

    # 驗證測試集指標與覆蓋率
    eval_pipe = make_pipe()
    eval_pipe.fit(train[CAT_COLS + NUM_COLS], train["log每坪月租"])
    p_te = eval_pipe.predict(test[CAT_COLS + NUM_COLS])
    pred_rent = np.exp(p_te) * test["坪數"].to_numpy()
    y_rent = test["月租金"].to_numpy()
    mae = mean_absolute_error(y_rent, pred_rent)
    mape = mean_absolute_percentage_error(y_rent, pred_rent)
    r2 = r2_score(y_rent, pred_rent)
    lo_te = p_te + test["出租型態"].map(q[INTERVAL[0]]).to_numpy()
    hi_te = p_te + test["出租型態"].map(q[INTERVAL[1]]).to_numpy()
    cov = float(((test["log每坪月租"] >= lo_te) & (test["log每坪月租"] <= hi_te)).mean())
    print(f"[EVAL 2026Q3] MAE={mae:,.0f} 元 | MAPE={mape:.2%} | R²={r2:.4f} | 80% 區間覆蓋率={cov:.1%}", flush=True)

    # 4. 以全部可用資料重新訓練最終 Model B 並存檔
    all_ok = df[usable].reset_index(drop=True)
    final_pipe = make_pipe()
    final_pipe.fit(all_ok[CAT_COLS + NUM_COLS], all_ok["log每坪月租"])

    out_model = MODEL_DIR / "xgb_rent_model_b.joblib"
    joblib.dump({
        "pipeline": final_pipe,
        "interval_log_quantiles": q,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "model_name": "XGBoost_Model_B_Spatial",
        "test_metrics": {"mae": mae, "mape": mape, "r2": r2, "coverage": cov},
    }, out_model)
    print(f"[OK] Saved {out_model.relative_to(ROOT).as_posix()} ({len(all_ok):,} rows, {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
