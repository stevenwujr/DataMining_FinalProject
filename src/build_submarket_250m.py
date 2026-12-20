"""產生全雙北 250 m 高解析度租屋微次市場網格（供 app.py 即時查詢與地圖呈現）。

流程與 src/cluster_submarket.py 一致：
1. 以 app 使用的 XGBoost（Model B + 生活機能）計算每筆成交的 TreeSHAP，
   拆成「區位溢價（行政區＋交通／醫療／學區＋生活機能）」與「物件條件」。
2. 將雙北所有精準定位成交（排除回退至行政區中心者）彙整至 250 m × 250 m 網格，
   僅保留成交 >= 10 筆的網格以確保統計穩定度。
3. 對應 1 km 六群次市場（submarket_cells.csv），並依區位溢價與套房比例賦予
   淺顯易懂的「微區位市場名稱」，同時預先換算 WGS84 邊界供 Folium 地圖直接繪製。

用法（在專案根目錄）：
    python src/build_submarket_250m.py

輸出：
    data/processed/submarket_cells_250m.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from xgboost import DMatrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from life_features import FEAT_OUT, LIFE_COLS  # noqa: E402
from train_model_b import CAT_COLS, MIN_DISTRICT_N, POI_NUM, extract_road  # noqa: E402
from train_model_life import MODEL_NUM, make_pipe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "xgb_rent_model_life.joblib"
CELLS_1KM = PROC / "submarket_cells.csv"
OUT = PROC / "submarket_cells_250m.csv"

CELL_M = 250
MIN_N = 10
LOCATION_PREFIX = "行政區_"
LOCATION_NUM = set(POI_NUM) | set(LIFE_COLS)

SUBMARKET_NAMES = {
    1: "北市核心",
    2: "都會內環",
    3: "都會外環",
    4: "汐止生活圈",
    5: "新北西南外圍",
    6: "淡水八里區",
    0: "偏遠零星聚落",
}


def is_location(col: str) -> bool:
    col = col.replace("missingindicator_", "")
    return col.startswith(LOCATION_PREFIX) or col in LOCATION_NUM


def classify_micro_zone(prem: float, studio_pct: float) -> tuple[str, str]:
    """依區位溢價 (%) 與套房比例 (%) 給出淺顯易懂的微區名稱與代表色。"""
    if prem >= 45.0:
        return "頂級蛋黃核心", "#1d4ed8"
    if prem >= 32.0:
        if studio_pct >= 60.0:
            return "核心通勤套房區", "#2563eb"
        return "北市核心住宅區", "#3b82f6"
    if prem >= 18.0:
        return "精華商圈住宅區", "#0ea5e9"
    if prem >= 5.0:
        return "都會內環生活區", "#14b8a6"
    if prem >= -8.0:
        return "都會外環通勤區", "#84cc16"
    if prem >= -22.0:
        return "平價外圍通勤區", "#f59e0b"
    return "低租金遠郊區", "#ea580c"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(PROC / "rentals_features.csv", encoding="utf-8-sig", parse_dates=["租賃日期"])
    life = pd.read_csv(FEAT_OUT, encoding="utf-8-sig")
    df = df.merge(life, on="編號", how="left", validate="one_to_one")
    df["原行政區"] = df["縣市"] + df["鄉鎮市區"]
    df["行政區"] = df["原行政區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    df["路段"] = df["土地位置建物門牌"].map(extract_road)
    return df[df["極端每坪月租"] == 0].reset_index(drop=True)


def get_pipeline(df: pd.DataFrame):
    cols = CAT_COLS + MODEL_NUM
    try:
        bundle = joblib.load(MODEL)
        print(f"[OK] Loaded existing model: {MODEL.name}", flush=True)
        return bundle["pipeline"], bundle["cat_cols"] + bundle["num_cols"]
    except Exception as exc:
        print(f"[WARN] Could not unpickle {MODEL.name} ({exc}); fitting fresh XGBoost in memory...", flush=True)
        pipe = make_pipe().fit(df[cols], df["log每坪月租"])
        return pipe, cols


def top_roads(s: pd.Series) -> str:
    vc = s[s != ""].value_counts()
    return "、".join(vc.index[:2]) if len(vc) else "—"


def main() -> None:
    t0 = time.time()
    df = load_data()
    pipe, cols = get_pipeline(df)

    geo_ok = df["geocode_level"] != "district_centroid"
    d = df[geo_ok].reset_index(drop=True)
    print(f"精準定位案件：{len(d):,} 筆（排除行政區中心點回退 {(~geo_ok).sum():,} 筆）", flush=True)

    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = prep.transform(d[cols])
    names = prep.get_feature_names_out()
    contrib = model.get_booster().predict(DMatrix(Xt, feature_names=list(names)), pred_contribs=True)
    loc_mask = np.array([is_location(c) for c in names])
    sv = contrib[:, :-1]
    d["區位_log"] = sv[:, loc_mask].sum(axis=1)
    d["物件_log"] = sv[:, ~loc_mask].sum(axis=1)

    d["gx"] = np.floor(d["x_3826"] / CELL_M).astype(int)
    d["gy"] = np.floor(d["y_3826"] / CELL_M).astype(int)
    d["cid"] = d["gx"].astype(str) + "_" + d["gy"].astype(str)
    d["cid_1km"] = (np.floor(d["x_3826"] / 1000).astype(int).astype(str) + "_" +
                    np.floor(d["y_3826"] / 1000).astype(int).astype(str))

    g = d.groupby("cid")
    cells = pd.DataFrame({
        "gx": g["gx"].first(),
        "gy": g["gy"].first(),
        "cid_1km": g["cid_1km"].first(),
        "筆數": g.size(),
        "區位溢價": np.expm1(g["區位_log"].median()) * 100,
        "物件條件": np.expm1(g["物件_log"].median()) * 100,
        "每坪月租": g["每坪月租"].median(),
        "套房比例": g["出租型態"].agg(lambda s: s.isin(["獨立套房", "分租套房", "分租雅房"]).mean()) * 100,
        "屋齡": g["屋齡"].median(),
        "捷運距離": g["mrt_walk_dist_m"].median(),
        "行政區": g["原行政區"].agg(lambda s: s.mode().iat[0]),
        "主要路段": g["路段"].agg(top_roads),
    })

    total_cells = len(cells)
    cells = cells[cells["筆數"] >= MIN_N].copy()
    print(f"250 m 網格：{len(cells):,} / {total_cells:,} 格達門檻（≥ {MIN_N} 筆），"
          f"涵蓋 {cells['筆數'].sum():,} 筆（{cells['筆數'].sum() / len(d):.1%}）", flush=True)

    # 對應 1 km 六群次市場
    c1 = pd.read_csv(CELLS_1KM, encoding="utf-8-sig").set_index("格子")["次市場"]
    cells["次市場"] = cells["cid_1km"].map(c1).fillna(-1).astype(int)
    cells["次市場名稱"] = cells["次市場"].map(lambda k: SUBMARKET_NAMES.get(k, "零星／未分群"))

    # 賦予淺顯易懂的微區名稱與色碼
    labels = [classify_micro_zone(p, st) for p, st in zip(cells["區位溢價"], cells["套房比例"])]
    cells["微區名稱"] = [x[0] for x in labels]
    cells["微區顏色"] = [x[1] for x in labels]

    # 計算 TWD97 中心點與 WGS84 邊界（供 Folium 直接畫框，不需在瀏覽器端投影）
    cells["x"] = (cells["gx"] + 0.5) * CELL_M
    cells["y"] = (cells["gy"] + 0.5) * CELL_M
    tr = Transformer.from_crs(3826, 4326, always_xy=True)
    lon_min, lat_min = tr.transform(cells["gx"].to_numpy() * CELL_M, cells["gy"].to_numpy() * CELL_M)
    lon_max, lat_max = tr.transform((cells["gx"].to_numpy() + 1) * CELL_M, (cells["gy"].to_numpy() + 1) * CELL_M)
    cells["lat_min"] = np.round(lat_min, 6)
    cells["lat_max"] = np.round(lat_max, 6)
    cells["lon_min"] = np.round(lon_min, 6)
    cells["lon_max"] = np.round(lon_max, 6)

    out = cells.reset_index().rename(columns={"cid": "格子"})
    round_cols = ["區位溢價", "物件條件", "每坪月租", "套房比例", "屋齡", "捷運距離"]
    out[round_cols] = out[round_cols].round(1)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(out):,} cells -> {OUT.relative_to(ROOT).as_posix()} ({time.time() - t0:.1f}s)", flush=True)
    print("\n各微區分布：")
    print(out.groupby("微區名稱").agg(格數=("筆數", "size"), 總筆數=("筆數", "sum"),
                                   均溢價=("區位溢價", "mean")).sort_values("均溢價", ascending=False).round(1))


if __name__ == "__main__":
    main()
