"""雙北租賃市場空間特徵工程（四階段 Pipeline）。

用法（在專案根目錄）：
    python src/spatial_features.py

輸入：
    data/processed/rentals_clean.csv
    data/processed/rentals_geocoded.csv
    data/processed/taipei_newtaipei_transit_stations.csv
    data/processed/taipei_newtaipei_hospitals.csv
    data/processed/taipei_newtaipei_schools.csv

輸出：
    data/processed/rentals_features.csv   原始清理資料 + 完整空間/交互/OOF空間平滑特徵
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

TEST_QUARTER = "2026Q3"
SEED = 42
WALK_FACTOR = 1.25  # 直線距離轉真實步行距離曲折係數

# 高鐵站相對旅運量權重（臺北最大樞紐、板橋次之、南港第三）
HSR_TRAFFIC_WEIGHT = {"台北": 1.00, "臺北": 1.00, "板橋": 0.45, "南港": 0.30}

# 跨系統共構轉乘樞紐站名（高鐵/臺鐵/機捷/新北捷交會）
INTERCHANGE_NAMES = {
    "台北車站", "臺北", "台北", "板橋", "南港", "松山", "三重",
    "大坪林", "頂埔", "紅樹林", "十四張", "新北產業園區", "頭前庄",
    "景安", "中和", "鶯歌車站", "新埔", "新埔民生",
}


def wgs84_to_twd97(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 (EPSG:4326) -> TWD97 / TM2 (EPSG:3826, 單位：公尺)。"""
    a = 6378137.0
    b = 6356752.314245
    lon0 = math.radians(121.0)
    k0 = 0.9999
    dx = 250000.0

    e2 = (a * a - b * b) / (a * a)
    ep2 = e2 / (1.0 - e2)

    phi = np.radians(lat)
    lam = np.radians(lon)

    N = a / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    T = np.tan(phi) ** 2
    C = ep2 * np.cos(phi) ** 2
    A = (lam - lon0) * np.cos(phi)

    M = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
        - (35 * e2**3 / 3072) * np.sin(6 * phi)
    )

    x = dx + k0 * N * (
        A
        + (1 - T + C) * A**3 / 6
        + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120
    )
    y = k0 * (
        M
        + N
        * np.tan(phi)
        * (
            A**2 / 2
            + (5 - T + 9 * C + 4 * C**2) * A**4 / 24
            + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720
        )
    )
    return x, y


def to_xy(df_poi: pd.DataFrame) -> np.ndarray:
    x, y = wgs84_to_twd97(df_poi["lon"].to_numpy(dtype=float), df_poi["lat"].to_numpy(dtype=float))
    return np.column_stack([x, y])


def nearest_dist_and_idx(coords: np.ndarray, target_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(target_xy)
    dists, idxs = tree.query(coords, k=1)
    return dists, idxs


def count_within_radius(coords: np.ndarray, target_xy: np.ndarray, radius_m: float) -> np.ndarray:
    tree = cKDTree(target_xy)
    return np.array([len(nb) for nb in tree.query_ball_point(coords, r=radius_m)], dtype=np.int32)


def compute_oof_spatial_knn(df: pd.DataFrame, radius_m: float = 500.0) -> pd.DataFrame:
    """階段 4：嚴防 Data Leakage 的 Out-of-Fold 空間平滑與相對坪數特徵。

    - 訓練集（極端每坪月租 == 0 且非測試季）：使用 5-fold OOF，每筆僅用其他 4 folds 同出租型態且半徑 500m 內的鄰居。
    - 測試集（2026Q3）與極端值案件：僅使用完整訓練集鄰居計算。
    - 若半徑 500m 內同型態鄰居 < 3 筆，回退至同「縣市+鄉鎮市區+出租型態」訓練集中位數，再回退至全體同型態中位數。
    """
    usable = df["極端每坪月租"] == 0
    is_test = df["租賃季"] == TEST_QUARTER
    train_mask = (usable & ~is_test).to_numpy()
    train_idx = np.where(train_mask)[0]
    other_idx = np.where(~train_mask)[0]

    n = len(df)
    knn_rent = np.full(n, np.nan, dtype=np.float64)
    knn_area = np.full(n, np.nan, dtype=np.float64)
    knn_cnt = np.zeros(n, dtype=np.int32)

    coords = df[["x_3826", "y_3826"]].to_numpy(dtype=np.float64)
    unit_rent = df["每坪月租"].to_numpy(dtype=np.float64)
    area = df["坪數"].to_numpy(dtype=np.float64)
    rtype = df["出租型態"].to_numpy()
    dist_key = (df["縣市"] + df["鄉鎮市區"] + "|" + df["出租型態"]).to_numpy()

    def fill_from_ref(query_indices: np.ndarray, ref_indices: np.ndarray) -> None:
        # Fallback medians computed ONLY on ref_indices
        ref_df = pd.DataFrame({
            "dk": dist_key[ref_indices],
            "rt": rtype[ref_indices],
            "ur": unit_rent[ref_indices],
            "ar": area[ref_indices],
        })
        dk_rent = ref_df.groupby("dk")["ur"].median().to_dict()
        dk_area = ref_df.groupby("dk")["ar"].median().to_dict()
        rt_rent = ref_df.groupby("rt")["ur"].median().to_dict()
        rt_area = ref_df.groupby("rt")["ar"].median().to_dict()
        global_rent = float(np.median(unit_rent[ref_indices]))
        global_area = float(np.median(area[ref_indices]))

        # Build one cKDTree per rental type
        for rt_val in np.unique(rtype[query_indices]):
            q_sub = query_indices[rtype[query_indices] == rt_val]
            r_sub = ref_indices[rtype[ref_indices] == rt_val]
            if len(r_sub) == 0:
                for qi in q_sub:
                    knn_rent[qi] = dk_rent.get(dist_key[qi], global_rent)
                    knn_area[qi] = dk_area.get(dist_key[qi], global_area)
                continue

            tree = cKDTree(coords[r_sub])
            neighbors_list = tree.query_ball_point(coords[q_sub], r=radius_m)
            r_ur = unit_rent[r_sub]
            r_ar = area[r_sub]

            for qi, nbs in zip(q_sub, neighbors_list):
                cnt = len(nbs)
                knn_cnt[qi] = cnt
                if cnt >= 3:
                    knn_rent[qi] = float(np.median(r_ur[nbs]))
                    knn_area[qi] = float(np.median(r_ar[nbs]))
                else:
                    knn_rent[qi] = dk_rent.get(dist_key[qi], rt_rent.get(rt_val, global_rent))
                    knn_area[qi] = dk_area.get(dist_key[qi], rt_area.get(rt_val, global_area))

    # 1. 5-fold OOF for training rows
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_f, va_f in kf.split(train_idx):
        fill_from_ref(train_idx[va_f], train_idx[tr_f])

    # 2. Full training set as reference for test & extreme rows
    if len(other_idx) > 0:
        fill_from_ref(other_idx, train_idx)

    return pd.DataFrame({
        "spatial_knn_500m_unit_rent_med": np.round(knn_rent, 2),
        "spatial_knn_500m_log_unit_rent": np.round(np.log(np.maximum(knn_rent, 1.0)), 6),
        "spatial_knn_500m_count": knn_cnt,
        "spatial_knn_500m_log_count": np.round(np.log1p(knn_cnt), 4),
        "rel_area_ratio_500m": np.round(area / np.maximum(knn_area, 1.0), 4),
    })


def build_features() -> pd.DataFrame:
    df = pd.read_csv(PROC / "rentals_clean.csv", encoding="utf-8-sig")
    geo = pd.read_csv(PROC / "rentals_geocoded.csv", encoding="utf-8-sig")
    df = df.merge(geo, on="編號", how="left", validate="one_to_one")

    transit = pd.read_csv(PROC / "taipei_newtaipei_transit_stations.csv", encoding="utf-8-sig")
    hospitals = pd.read_csv(PROC / "taipei_newtaipei_hospitals.csv", encoding="utf-8-sig")
    schools = pd.read_csv(PROC / "taipei_newtaipei_schools.csv", encoding="utf-8-sig")

    coords = df[["x_3826", "y_3826"]].to_numpy(dtype=np.float64)

    # =========================================================================
    # 階段 2A：交通節點（MRT / 輕軌 / 機捷 / 高鐵 / 臺鐵）
    # =========================================================================
    mrt = transit[transit["station_type"] == "MRT"].reset_index(drop=True)
    hsr = transit[transit["station_type"] == "HSR"].reset_index(drop=True)
    tra = transit[transit["station_type"] == "TRA"].reset_index(drop=True)

    mrt_xy = to_xy(mrt)
    mrt_dist, mrt_idx = nearest_dist_and_idx(coords, mrt_xy)
    mrt_walk = mrt_dist * WALK_FACTOR
    mrt_interchange_flag = (
        (mrt["line_count"] >= 2) | (mrt["station_name"].isin(INTERCHANGE_NAMES))
    ).astype(int).to_numpy()

    df["mrt_walk_dist_m"] = np.round(mrt_walk, 1)
    df["mrt_dist_clipped"] = np.round(np.minimum(mrt_walk, 800.0), 1)
    df["mrt_core_350m"] = (mrt_walk <= 350.0).astype(np.int8)
    df["mrt_sub_700m"] = ((mrt_walk > 350.0) & (mrt_walk <= 700.0)).astype(np.int8)
    df["mrt_count_800m"] = count_within_radius(coords, mrt_xy, radius_m=800.0 / WALK_FACTOR)
    df["mrt_nearest_is_interchange"] = mrt_interchange_flag[mrt_idx].astype(np.int8)

    tra_xy = to_xy(tra)
    tra_dist, _ = nearest_dist_and_idx(coords, tra_xy)
    df["tra_dist_clipped"] = np.round(np.minimum(tra_dist * WALK_FACTOR, 1500.0), 1)

    hsr_xy = to_xy(hsr)
    hsr_dist, hsr_idx = nearest_dist_and_idx(coords, hsr_xy)
    hsr_weights = hsr["station_name"].map(HSR_TRAFFIC_WEIGHT).fillna(0.3).to_numpy()
    df["hsr_dist_m"] = np.round(hsr_dist, 1)
    df["hsr_core_500m"] = (hsr_dist <= 500.0).astype(np.int8)
    df["hsr_commute_2km"] = ((hsr_dist > 500.0) & (hsr_dist <= 2000.0)).astype(np.int8)
    df["hsr_weighted_access"] = np.round(hsr_weights[hsr_idx] / (hsr_dist / 1000.0 + 0.5), 4)

    # =========================================================================
    # 階段 2B：醫療設施（醫學中心 / 教學醫院 甜甜圈折溢價）
    # =========================================================================
    hosp_xy = to_xy(hospitals)
    hosp_dist, hosp_idx = nearest_dist_and_idx(coords, hosp_xy)
    hosp_walk = hosp_dist * WALK_FACTOR
    hosp_is_teach = hospitals["is_teaching_hospital"].to_numpy(dtype=np.int8)

    df["hosp_dist_m"] = np.round(hosp_dist, 1)
    df["hosp_donut_penalty"] = (hosp_dist <= 200.0).astype(np.int8)
    df["hosp_golden_ring"] = ((hosp_dist > 200.0) & (hosp_walk <= 1000.0)).astype(np.int8)
    df["hosp_teaching_corridor"] = (
        (hosp_dist > 200.0) & (hosp_walk <= 1500.0) & (hosp_is_teach[hosp_idx] == 1)
    ).astype(np.int8)

    mc = hospitals[hospitals["is_medical_center"] == 1].reset_index(drop=True)
    mc_xy = to_xy(mc)
    mc_dist, _ = nearest_dist_and_idx(coords, mc_xy)
    mc_walk = mc_dist * WALK_FACTOR
    df["med_center_dist_clipped"] = np.round(np.minimum(mc_walk, 2000.0), 1)
    df["med_center_golden_ring"] = ((mc_dist > 200.0) & (mc_walk <= 1000.0)).astype(np.int8)

    # =========================================================================
    # 階段 2C：明星學區（滿額國小 / 滿額國中 / 明星高中 / 知名大專院校）
    # =========================================================================
    elem = schools[schools["category"] == "滿額國小"].reset_index(drop=True)
    jh = schools[schools["category"] == "滿額國中"].reset_index(drop=True)
    hs = schools[schools["category"] == "明星高中"].reset_index(drop=True)
    univ = schools[schools["category"] == "知名大專院校"].reset_index(drop=True)

    elem_dist, _ = nearest_dist_and_idx(coords, to_xy(elem))
    elem_walk = elem_dist * WALK_FACTOR
    df["top_elem_dist_clipped"] = np.round(np.minimum(elem_walk, 1000.0), 1)
    df["top_elem_noise_100m"] = (elem_walk <= 100.0).astype(np.int8)
    df["top_elem_golden_ring"] = ((elem_walk > 100.0) & (elem_walk <= 500.0)).astype(np.int8)

    jh_dist, jh_idx = nearest_dist_and_idx(coords, to_xy(jh))
    jh_walk = jh_dist * WALK_FACTOR
    same_dist_jh = (df["鄉鎮市區"].to_numpy() == jh["district"].to_numpy()[jh_idx])
    df["top_jh_dist_clipped"] = np.round(np.minimum(jh_walk, 1200.0), 1)
    df["in_top_jh_zone"] = ((jh_walk <= 800.0) & same_dist_jh).astype(np.int8)

    hs_dist, _ = nearest_dist_and_idx(coords, to_xy(hs))
    df["top_hs_dist_clipped"] = np.round(np.minimum(hs_dist * WALK_FACTOR, 1500.0), 1)

    univ_dist, _ = nearest_dist_and_idx(coords, to_xy(univ))
    univ_walk = univ_dist * WALK_FACTOR
    df["univ_dist_clipped"] = np.round(np.minimum(univ_walk, 1500.0), 1)
    df["univ_core_500m"] = (univ_walk <= 500.0).astype(np.int8)
    df["univ_ring_1000m"] = ((univ_walk > 500.0) & (univ_walk <= 1000.0)).astype(np.int8)

    # =========================================================================
    # 階段 3：領域交互作用項（Domain Interaction Features）
    # =========================================================================
    is_suite = df["出租型態"].astype(str).str.contains("套房|雅房").astype(np.int8)
    has_elev = df["有電梯"].fillna(0).astype(np.int8)
    has_guard = df["有管理員"].fillna(0).astype(np.int8)
    has_mgmt = df["有管理組織"].fillna(0).astype(np.int8)
    rooms = df["房"].fillna(0)
    age = df["屋齡"].fillna(df["屋齡"].median())
    area = np.maximum(df["坪數"].to_numpy(dtype=float), 3.0)

    # 1. 學區設籍老屋套利（明星額滿國中學區內非社宅之高屋齡物件）
    df["feat_jh_arbitrage"] = (
        df["in_top_jh_zone"] * (df["社會住宅包租代管"] == 0).astype(np.int8) * (age >= 25).astype(np.int8)
    ).astype(np.int8)
    # 2. 國小陪讀電梯家庭宅
    df["feat_elem_family"] = (
        df["top_elem_golden_ring"] * (rooms >= 2).astype(np.int8) * has_elev
    ).astype(np.int8)
    # 3. 輪班醫護品質溢價
    df["feat_nurse_quality"] = (
        df["hosp_golden_ring"] * (has_elev + has_guard + has_mgmt)
    ).astype(np.int8)
    # 4. 實習醫學生 / 大學生微型套房單坪溢價
    df["feat_student_micro"] = np.round(
        ((df["hosp_teaching_corridor"] == 1) | (df["univ_core_500m"] == 1)).astype(float)
        * is_suite.to_numpy(dtype=float)
        * (1.0 / area),
        5,
    )
    # 5. 捷運核心小宅單坪溢價
    df["feat_mrt_small_unit"] = np.round(
        df["mrt_core_350m"].to_numpy(dtype=float) * (1.0 / area),
        5,
    )

    # =========================================================================
    # 階段 4：微區域空間平滑與相對坪數特徵（Out-of-Fold Spatial KNN）
    # =========================================================================
    knn_df = compute_oof_spatial_knn(df, radius_m=500.0)
    df = pd.concat([df, knn_df], axis=1)

    out_path = PROC / "rentals_features.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df):,} rows x {df.shape[1]} cols -> {out_path}")
    return df


if __name__ == "__main__":
    build_features()
