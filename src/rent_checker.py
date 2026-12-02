"""租金合理性檢查（Model B：空間 POI ＋ 領域交互特徵版）：
給定物件條件與微區位（路段／鄰近捷運站／全區典型位置），即時計算交通、醫療、學區空間特徵，
回傳合理租金區間、偏貴／合理／划算判斷、周邊機能摘要與 SHAP 解釋。

供 app.py（Streamlit 介面）使用，也可單獨 import 測試：
    from rent_checker import RentChecker
    rc = RentChecker()
    rc.check({...條件...}, asking_rent=18000)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from spatial_features import (
    HSR_TRAFFIC_WEIGHT,
    INTERCHANGE_NAMES,
    WALK_FACTOR,
    wgs84_to_twd97,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "xgb_rent_model_b.joblib"
CLEAN = PROC / "rentals_clean.csv"
CLUSTERS = PROC / "district_clusters.csv"
ROADS = PROC / "road_coords.csv"

# 使用者介面不問、用典型值帶入的欄位
DEFAULTS = {
    "有隔間": 1, "租期月數": 12, "續租": 0, "多人共同承租": 0, "租金含稅": 0,
    "含增建或未登記": 0, "僅租部分面積": 0, "面積含車位": 0,
}
EQUIPMENT = ["冷氣", "熱水器", "洗衣機", "冰箱", "網路", "有線電視", "瓦斯"]

TRANSIT_COLS = {
    "mrt_walk_dist_m", "mrt_dist_clipped", "mrt_core_350m", "mrt_sub_700m",
    "mrt_count_800m", "mrt_nearest_is_interchange", "tra_dist_clipped",
    "hsr_dist_m", "hsr_core_500m", "hsr_commute_2km", "hsr_weighted_access",
    "feat_mrt_small_unit",
}
HOSP_COLS = {
    "hosp_dist_m", "hosp_donut_penalty", "hosp_golden_ring", "hosp_teaching_corridor",
    "med_center_dist_clipped", "med_center_golden_ring", "feat_nurse_quality",
}
SCHOOL_COLS = {
    "top_elem_dist_clipped", "top_elem_noise_100m", "top_elem_golden_ring",
    "top_jh_dist_clipped", "in_top_jh_zone", "top_hs_dist_clipped",
    "univ_dist_clipped", "univ_core_500m", "univ_ring_1000m",
    "feat_jh_arbitrage", "feat_elem_family", "feat_student_micro",
}

FEATURE_LABELS = {
    "行政區": "行政區", "出租型態": "出租型態", "建物型態": "建物型態", "租賃住宅服務": "租賃住宅服務",
    "坪數": "坪數", "屋齡": "屋齡", "樓層": "樓層", "總樓層數": "總樓層數", "樓層比": "樓層高低",
    "房": "房數", "廳": "廳數", "衛": "衛浴數", "社會住宅包租代管": "社宅包租代管",
    "附傢俱": "附傢俱", "有電梯": "電梯", "有管理員": "管理員", "有管理組織": "管理組織",
    "租金含管理費": "租金含管理費", "設備數": "設備數量", "月份序": "成交時間",
}


@dataclass
class CheckResult:
    predicted: float          # 模型預測月租
    low: float                # 合理區間下限（80%）
    high: float               # 合理區間上限
    verdict: str | None       # 偏貴／合理／划算（沒輸入開價時為 None）
    gap: float | None         # 開價相對預測值的差距（比例）
    contributions: pd.Series  # 各條件對每坪月租的影響（比例，已合併類別與空間群組）
    nearby: dict              # 周邊最近捷運、醫院、滿額學區與大學資訊


class RentChecker:
    def __init__(self) -> None:
        bundle = joblib.load(MODEL)
        self.pipe = bundle["pipeline"]
        self.q = bundle["interval_log_quantiles"]
        self.cat_cols, self.num_cols = bundle["cat_cols"], bundle["num_cols"]
        self.test_metrics = bundle.get("test_metrics", {})

        self.data = pd.read_csv(CLEAN, encoding="utf-8-sig", parse_dates=["租賃日期"])
        self.data["行政區"] = self.data["縣市"] + self.data["鄉鎮市區"]
        self.latest_month = int(
            (self.data["租賃日期"].dt.year.max() - 2023) * 12
            + self.data.loc[self.data["租賃日期"].idxmax(), "租賃日期"].month - 7
        )
        self.clusters = pd.read_csv(CLUSTERS, encoding="utf-8-sig").set_index("行政區")
        self.road_df = pd.read_csv(ROADS, encoding="utf-8-sig")

        # 載入三大空間 POI 資料集並建立 TWD97 cKDTree
        self._init_spatial_trees()

        enc = self.pipe.named_steps["prep"].named_transformers_["cat"]
        self.known_districts = set(enc.categories_[self.cat_cols.index("行政區")])
        self._explainer = None

    def _init_spatial_trees(self) -> None:
        def make_xy(df_poi: pd.DataFrame) -> np.ndarray:
            x, y = wgs84_to_twd97(df_poi["lon"].to_numpy(float), df_poi["lat"].to_numpy(float))
            return np.column_stack([x, y])

        transit = pd.read_csv(PROC / "taipei_newtaipei_transit_stations.csv", encoding="utf-8-sig")
        hospitals = pd.read_csv(PROC / "taipei_newtaipei_hospitals.csv", encoding="utf-8-sig")
        schools = pd.read_csv(PROC / "taipei_newtaipei_schools.csv", encoding="utf-8-sig")

        self.mrt = transit[transit["station_type"] == "MRT"].reset_index(drop=True)
        self.hsr = transit[transit["station_type"] == "HSR"].reset_index(drop=True)
        self.tra = transit[transit["station_type"] == "TRA"].reset_index(drop=True)
        self.hosp = hospitals.reset_index(drop=True)
        self.mc = hospitals[hospitals["is_medical_center"] == 1].reset_index(drop=True)
        self.elem = schools[schools["category"] == "滿額國小"].reset_index(drop=True)
        self.jh = schools[schools["category"] == "滿額國中"].reset_index(drop=True)
        self.hs = schools[schools["category"] == "明星高中"].reset_index(drop=True)
        self.univ = schools[schools["category"] == "知名大專院校"].reset_index(drop=True)

        self.mrt_xy = make_xy(self.mrt)
        self.tree_mrt = cKDTree(self.mrt_xy)
        self.tree_hsr = cKDTree(make_xy(self.hsr))
        self.tree_tra = cKDTree(make_xy(self.tra))
        self.tree_hosp = cKDTree(make_xy(self.hosp))
        self.tree_mc = cKDTree(make_xy(self.mc))
        self.tree_elem = cKDTree(make_xy(self.elem))
        self.tree_jh = cKDTree(make_xy(self.jh))
        self.tree_hs = cKDTree(make_xy(self.hs))
        self.tree_univ = cKDTree(make_xy(self.univ))

        # 各行政區預設典型座標（以路段中位數加權）
        self.dist_coords = (
            self.road_df.groupby(["縣市", "鄉鎮市區"])
            .agg(x_3826=("x_3826", "median"), y_3826=("y_3826", "median"))
            .to_dict("index")
        )

    # ---------- 選單選項 ----------
    def districts(self, city: str) -> list[str]:
        d = self.data[self.data["縣市"] == city]
        return d["鄉鎮市區"].value_counts().index.tolist()

    def roads(self, city: str, district: str) -> list[str]:
        sub = self.road_df[(self.road_df["縣市"] == city) & (self.road_df["鄉鎮市區"] == district)]
        return sub["路段"].tolist()

    def mrt_stations(self, city: str, district: str) -> list[str]:
        sub = self.mrt[(self.mrt["city"] == city) & (self.mrt["district"] == district)]
        if len(sub) == 0:
            sub = self.mrt[self.mrt["city"] == city]
        return [f"{r['station_name']}（{r['lines']}）" for _, r in sub.iterrows()]

    def resolve_location(
        self, city: str, district: str, mode: str, selection: str | None = None
    ) -> tuple[float, float, str]:
        """回傳 (x_3826, y_3826, 顯示標籤)。"""
        if mode == "路段" and selection:
            sub = self.road_df[
                (self.road_df["縣市"] == city)
                & (self.road_df["鄉鎮市區"] == district)
                & (self.road_df["路段"] == selection)
            ]
            if len(sub):
                r = sub.iloc[0]
                return float(r["x_3826"]), float(r["y_3826"]), f"{city}{district}{selection}"

        if mode == "鄰近捷運站" and selection:
            st_name = selection.split("（")[0]
            sub = self.mrt[(self.mrt["city"] == city) & (self.mrt["station_name"] == st_name)]
            if len(sub):
                idx = sub.index[0]
                return float(self.mrt_xy[idx, 0]), float(self.mrt_xy[idx, 1]), f"捷運{st_name}站周邊"

        pt = self.dist_coords.get((city, district))
        if pt:
            return float(pt["x_3826"]), float(pt["y_3826"]), f"{city}{district}（典型位置）"
        return 304000.0, 2770000.0, f"{city}{district}"

    def options(self, col: str) -> list[str]:
        return self.data[col].value_counts().index.tolist()

    def market_type(self, district: str) -> str | None:
        if district in self.clusters.index:
            r = self.clusters.loc[district]
            return None if r["群"] == 0 else str(r["市場類型"])
        return None

    # ---------- 空間特徵計算 ----------
    def compute_spatial_dict(self, x_3826: float, y_3826: float, row: dict) -> tuple[dict, dict]:
        pt = np.array([x_3826, y_3826], dtype=float)

        # 1. Transit
        mrt_d, mrt_i = self.tree_mrt.query(pt, k=1)
        mrt_walk = float(mrt_d * WALK_FACTOR)
        mrt_row = self.mrt.iloc[int(mrt_i)]
        mrt_interchange = int(
            (mrt_row["line_count"] >= 2) or (mrt_row["station_name"] in INTERCHANGE_NAMES)
        )
        mrt_cnt_800 = len(self.tree_mrt.query_ball_point(pt, r=800.0 / WALK_FACTOR))

        tra_d, _ = self.tree_tra.query(pt, k=1)
        hsr_d, hsr_i = self.tree_hsr.query(pt, k=1)
        hsr_row = self.hsr.iloc[int(hsr_i)]
        hsr_w = HSR_TRAFFIC_WEIGHT.get(str(hsr_row["station_name"]), 0.30)

        # 2. Hospitals
        hosp_d, hosp_i = self.tree_hosp.query(pt, k=1)
        hosp_walk = float(hosp_d * WALK_FACTOR)
        hosp_row = self.hosp.iloc[int(hosp_i)]
        mc_d, mc_i = self.tree_mc.query(pt, k=1)
        mc_walk = float(mc_d * WALK_FACTOR)
        mc_row = self.mc.iloc[int(mc_i)]

        # 3. Schools
        elem_d, elem_i = self.tree_elem.query(pt, k=1)
        elem_walk = float(elem_d * WALK_FACTOR)
        elem_row = self.elem.iloc[int(elem_i)]

        jh_d, jh_i = self.tree_jh.query(pt, k=1)
        jh_walk = float(jh_d * WALK_FACTOR)
        jh_row = self.jh.iloc[int(jh_i)]
        in_top_jh = int((jh_walk <= 800.0) and (row["鄉鎮市區"] == jh_row["district"]))

        hs_d, _ = self.tree_hs.query(pt, k=1)
        univ_d, univ_i = self.tree_univ.query(pt, k=1)
        univ_walk = float(univ_d * WALK_FACTOR)
        univ_row = self.univ.iloc[int(univ_i)]

        # 4. Spatial features + Domain Interactions
        mrt_core = int(mrt_walk <= 350.0)
        hosp_golden = int((hosp_d > 200.0) and (hosp_walk <= 1000.0))
        hosp_teach_corr = int(
            (hosp_d > 200.0) and (hosp_walk <= 1500.0) and (int(hosp_row["is_teaching_hospital"]) == 1)
        )
        elem_golden = int((elem_walk > 100.0) and (elem_walk <= 500.0))
        univ_core = int(univ_walk <= 500.0)

        is_suite = int(any(k in str(row["出租型態"]) for k in ("套房", "雅房")))
        area = max(float(row["坪數"]), 3.0)
        age = float(row.get("屋齡", 25.0))
        rooms = float(row.get("房", 0))
        has_elev = int(row.get("有電梯", 0))
        has_guard = int(row.get("有管理員", 0))
        has_mgmt = int(row.get("有管理組織", has_guard))
        is_social = int(row.get("社會住宅包租代管", 0))

        sp = {
            "mrt_walk_dist_m": round(mrt_walk, 1),
            "mrt_dist_clipped": round(min(mrt_walk, 800.0), 1),
            "mrt_core_350m": mrt_core,
            "mrt_sub_700m": int((mrt_walk > 350.0) and (mrt_walk <= 700.0)),
            "mrt_count_800m": int(mrt_cnt_800),
            "mrt_nearest_is_interchange": mrt_interchange,
            "tra_dist_clipped": round(min(float(tra_d * WALK_FACTOR), 1500.0), 1),
            "hsr_dist_m": round(float(hsr_d), 1),
            "hsr_core_500m": int(hsr_d <= 500.0),
            "hsr_commute_2km": int((hsr_d > 500.0) and (hsr_d <= 2000.0)),
            "hsr_weighted_access": round(hsr_w / (float(hsr_d) / 1000.0 + 0.5), 4),
            "hosp_dist_m": round(float(hosp_d), 1),
            "hosp_donut_penalty": int(hosp_d <= 200.0),
            "hosp_golden_ring": hosp_golden,
            "hosp_teaching_corridor": hosp_teach_corr,
            "med_center_dist_clipped": round(min(mc_walk, 2000.0), 1),
            "med_center_golden_ring": int((mc_d > 200.0) and (mc_walk <= 1000.0)),
            "top_elem_dist_clipped": round(min(elem_walk, 1000.0), 1),
            "top_elem_noise_100m": int(elem_walk <= 100.0),
            "top_elem_golden_ring": elem_golden,
            "top_jh_dist_clipped": round(min(jh_walk, 1200.0), 1),
            "in_top_jh_zone": in_top_jh,
            "top_hs_dist_clipped": round(min(float(hs_d * WALK_FACTOR), 1500.0), 1),
            "univ_dist_clipped": round(min(univ_walk, 1500.0), 1),
            "univ_core_500m": univ_core,
            "univ_ring_1000m": int((univ_walk > 500.0) and (univ_walk <= 1000.0)),
            "feat_jh_arbitrage": int(in_top_jh * (1 - is_social) * int(age >= 25)),
            "feat_elem_family": int(elem_golden * int(rooms >= 2) * has_elev),
            "feat_nurse_quality": int(hosp_golden * (has_elev + has_guard + has_mgmt)),
            "feat_student_micro": round(float((hosp_teach_corr == 1) or (univ_core == 1)) * is_suite / area, 5),
            "feat_mrt_small_unit": round(float(mrt_core) / area, 5),
        }
        nearby = {
            "mrt_name": str(mrt_row["station_name"]),
            "mrt_lines": str(mrt_row["lines"]),
            "mrt_walk_m": int(round(mrt_walk)),
            "hsr_name": str(hsr_row["station_name"]),
            "hsr_dist_km": round(float(hsr_d) / 1000.0, 2),
            "hosp_name": str(hosp_row["short_name"]),
            "hosp_level": str(hosp_row["level"]),
            "hosp_dist_m": int(round(hosp_d)),
            "mc_name": str(mc_row["short_name"]),
            "mc_walk_m": int(round(mc_walk)),
            "elem_name": str(elem_row["school_name"]),
            "elem_walk_m": int(round(elem_walk)),
            "jh_name": str(jh_row["school_name"]),
            "jh_walk_m": int(round(jh_walk)),
            "in_top_jh_zone": bool(in_top_jh),
            "univ_name": str(univ_row["school_name"]),
            "univ_walk_m": int(round(univ_walk)),
        }
        return sp, nearby

    # ---------- 核心 ----------
    def build_row(self, x: dict) -> tuple[pd.DataFrame, dict]:
        row = {**DEFAULTS, **x}
        district = row["縣市"] + row["鄉鎮市區"]
        row["行政區"] = district if district in self.known_districts else row["縣市"] + "其他偏遠區"
        row["樓層比"] = row["樓層"] / row["總樓層數"] if row.get("總樓層數") else np.nan
        row["社會住宅包租代管"] = int("社會住宅" in row["租賃住宅服務"])
        row["有管理組織"] = row.get("有管理組織", row["有管理員"])
        equip = row.pop("設備", [])
        for e in EQUIPMENT:
            row[f"設備_{e}"] = int(e in equip)
        row["設備數"] = len(equip)
        row["月份序"] = self.latest_month

        # 取得 TWD97 座標並即時計算 31 項空間 POI 與交互特徵
        if "x_3826" in row and "y_3826" in row:
            x_m, y_m = float(row["x_3826"]), float(row["y_3826"])
            loc_label = row.get("位置標籤", f"{row['縣市']}{row['鄉鎮市區']}")
        else:
            x_m, y_m, loc_label = self.resolve_location(
                row["縣市"], row["鄉鎮市區"],
                row.get("定位方式", "全區典型位置"),
                row.get("位置選擇"),
            )
        sp, nearby = self.compute_spatial_dict(x_m, y_m, row)
        nearby["location_label"] = loc_label
        row.update(sp)
        return pd.DataFrame([row])[self.cat_cols + self.num_cols], nearby

    def check(self, x: dict, asking_rent: float | None = None) -> CheckResult:
        X, nearby = self.build_row(x)
        log_ping = float(self.pipe.predict(X)[0])
        ping = float(X["坪數"].iloc[0])
        q = self.q.loc[X["出租型態"].iloc[0]]
        pred = np.exp(log_ping) * ping
        low = np.exp(log_ping + q[0.10]) * ping
        high = np.exp(log_ping + q[0.90]) * ping
        verdict = gap = None
        if asking_rent:
            gap = asking_rent / pred - 1
            verdict = "偏貴" if asking_rent > high else "划算" if asking_rent < low else "合理"
        return CheckResult(pred, low, high, verdict, gap, self.explain(X), nearby)

    def explain(self, X: pd.DataFrame) -> pd.Series:
        """SHAP：這間房的各項條件讓每坪月租比『平均物件』高或低多少（%）。"""
        import shap
        prep, model = self.pipe.named_steps["prep"], self.pipe.named_steps["model"]
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(model)
        Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
        sv = self._explainer.shap_values(Xt)[0]

        def origin(col: str) -> str:
            for c in self.cat_cols:
                if col.startswith(c + "_"):
                    return c
            col = col.replace("missingindicator_", "")
            if col in TRANSIT_COLS:
                return "交通機能（捷運／高鐵／臺鐵）"
            if col in HOSP_COLS:
                return "醫療機能（醫院／醫學中心）"
            if col in SCHOOL_COLS:
                return "明星學區與大學"
            if col.startswith("設備_") or col == "設備數":
                return "設備"
            return FEATURE_LABELS.get(col, col)

        s = pd.Series(sv, index=[origin(c) for c in Xt.columns]).groupby(level=0).sum()
        return np.expm1(s).sort_values(key=np.abs, ascending=False)

    def comparables(self, x: dict, n: int = 10) -> tuple[pd.DataFrame, dict]:
        """同區、同出租型態、坪數相近（±30%）的近一年成交案件。"""
        d = self.data
        cutoff = d["租賃日期"].max() - pd.DateOffset(years=1)
        m = (
            (d["縣市"] == x["縣市"]) & (d["鄉鎮市區"] == x["鄉鎮市區"])
            & (d["出租型態"] == x["出租型態"])
            & d["坪數"].between(x["坪數"] * 0.7, x["坪數"] * 1.3)
            & (d["租賃日期"] >= cutoff)
            & (d["極端每坪月租"] == 0)
        )
        sub = d[m].copy()
        stats = {
            "筆數": len(sub),
            "月租中位數": sub["月租金"].median() if len(sub) else np.nan,
            "P25": sub["月租金"].quantile(0.25) if len(sub) else np.nan,
            "P75": sub["月租金"].quantile(0.75) if len(sub) else np.nan,
        }
        sub["坪數差"] = (sub["坪數"] - x["坪數"]).abs()
        cols = ["租賃日期", "土地位置建物門牌", "月租金", "坪數", "屋齡", "樓層", "附傢俱", "有電梯", "租賃住宅服務"]
        top = sub.sort_values(["坪數差", "租賃日期"], ascending=[True, False]).head(n)[cols]
        top["租賃日期"] = top["租賃日期"].dt.strftime("%Y-%m-%d")
        return top, stats
