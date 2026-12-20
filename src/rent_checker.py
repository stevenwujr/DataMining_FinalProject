"""租金合理性檢查（Model B ＋ 生活機能，83 特徵）：
給定物件條件與微區位（地圖點選／路段／鄰近捷運站／全區典型位置），即時計算交通、醫療、學區
與生活機能空間特徵，回傳合理租金區間、偏貴／合理／划算判斷、周邊機能摘要與 SHAP 解釋。

供 app.py（Streamlit 介面）使用，也可單獨 import 測試：
    from rent_checker import RentChecker
    rc = RentChecker()
    rc.check({...條件...}, asking_rent=18000)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from life_features import POI_OUT, build_life_features
from spatial_features import (
    HSR_TRAFFIC_WEIGHT,
    INTERCHANGE_NAMES,
    WALK_FACTOR,
    wgs84_to_twd97,
)
from train_model_b import extract_road

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "xgb_rent_model_life.joblib"
CLEAN = PROC / "rentals_clean.csv"
CLUSTERS = PROC / "district_clusters.csv"
SUBMARKET_1KM = PROC / "submarket_cells.csv"
SUBMARKET_250M = PROC / "submarket_cells_250m.csv"
ROADS = PROC / "road_coords.csv"
SUBMARKET_6_NAMES = {
    1: "北市核心",
    2: "都會內環",
    3: "都會外環",
    4: "汐止生活圈",
    5: "新北西南外圍",
    6: "淡水八里區",
    0: "偏遠零星聚落",
}
SUBMARKET_6_COLORS = {
    1: "#2563eb",
    2: "#3b82f6",
    3: "#14b8a6",
    4: "#f59e0b",
    5: "#fb923c",
    6: "#ea580c",
    0: "#78716c",
}
ROAD_LIFE = PROC / "road_life_stats.csv"
GEOCODED = PROC / "rentals_geocoded.csv"
LOCATE_MAX_M = 1500.0  # 地圖點選位置離最近成交物件超過此距離，視為沒有租屋資料

# 捷運站選單
MRT_RANK_RADIUS_M = 500.0    # 以車站周邊此範圍內的成交筆數排序（常用的站排前面）
MRT_NEARBY_EDGE_M = 250.0    # 隔壁區的站離本區成交物件在此距離內，也列為「鄰近」
MRT_NEARBY_FALLBACK_N = 5    # 區內沒有站時，改列最近的幾站
MRT_LINE_ORDER = ["淡水信義線", "新北投支線", "松山新店線", "小碧潭支線", "中和新蘆線", "板南線", "文湖線",
                  "環狀線", "三鶯線", "安坑輕軌", "淡海輕軌綠山線", "淡海輕軌藍海線", "桃園機場捷運"]
MRT_LINE_CODE = {"淡水信義線": "R", "新北投支線": "R", "松山新店線": "G", "小碧潭支線": "G",
                 "中和新蘆線": "O", "板南線": "BL", "文湖線": "BR", "環狀線": "Y", "三鶯線": "LB",
                 "安坑輕軌": "K", "淡海輕軌綠山線": "V", "淡海輕軌藍海線": "V", "桃園機場捷運": "A"}
MRT_LINE_SHORT = {"淡海輕軌綠山線": "淡海綠山", "淡海輕軌藍海線": "淡海藍海", "桃園機場捷運": "機場捷運"}


def short_line(line: str) -> str:
    """選單用的短路線名：淡水信義線 → 淡水信義；支線保留全名。"""
    if line in MRT_LINE_SHORT:
        return MRT_LINE_SHORT[line]
    return line[:-1] if line.endswith("線") and not line.endswith("支線") else line

LIFE_GROUP = "生活機能（餐飲／超商／超市…）"
ENOUGH = ("充足", "普通", "較少")
LIFE_LABELS = {"food": "餐飲", "conv": "便利商店", "super": "超市", "market": "傳統市場",
               "pharm": "藥局", "bank": "銀行"}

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
    life: dict                # 生活機能摘要（畫面顯示用）
    location: dict            # 實際估價位置（x/y、lat/lon、標籤、定位方式）


class RentChecker:
    def __init__(self) -> None:
        bundle = joblib.load(MODEL)
        self.pipe = bundle["pipeline"]
        self.q = bundle["interval_log_quantiles"]
        self.cat_cols, self.num_cols = bundle["cat_cols"], bundle["num_cols"]
        self.test_metrics = bundle.get("test_metrics", {})
        self.life_cols = bundle["life_cols"]
        self.life_ref = bundle["life_ref"]

        self.data = pd.read_csv(CLEAN, encoding="utf-8-sig", parse_dates=["租賃日期"])
        self.data["行政區"] = self.data["縣市"] + self.data["鄉鎮市區"]
        self.latest_month = int(
            (self.data["租賃日期"].dt.year.max() - 2023) * 12
            + self.data.loc[self.data["租賃日期"].idxmax(), "租賃日期"].month - 7
        )
        self.clusters = pd.read_csv(CLUSTERS, encoding="utf-8-sig").set_index("行政區")
        self.road_df = pd.read_csv(ROADS, encoding="utf-8-sig")

        # 載入 1 km 與 250 m 租屋次市場網格（供全雙北微區位分區查詢與地圖呈現）
        self.sub_1km = (pd.read_csv(SUBMARKET_1KM, encoding="utf-8-sig").set_index("格子")
                        if SUBMARKET_1KM.exists() else pd.DataFrame())
        if SUBMARKET_250M.exists():
            self.sub_250m = pd.read_csv(SUBMARKET_250M, encoding="utf-8-sig")
            self.sub_250m_idx = self.sub_250m.set_index("格子")
            self.tree_sub250 = cKDTree(self.sub_250m[["x", "y"]].to_numpy(float))
            self._dist_zone_cnt = self.sub_250m.groupby("行政區")["微區名稱"].nunique().to_dict()
        else:
            self.sub_250m = pd.DataFrame()
            self.sub_250m_idx = pd.DataFrame()
            self.tree_sub250 = None
            self._dist_zone_cnt = {}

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
            .agg(x_3826=("x_3826", "median"), y_3826=("y_3826", "median"),
                 lon=("lon", "median"), lat=("lat", "median"))
            .to_dict("index")
        )

        # 生活機能設施點位（OSM）
        self.poi = pd.read_csv(POI_OUT, encoding="utf-8-sig")
        self.tree_poi = cKDTree(self.poi[["x_3826", "y_3826"]].to_numpy(float))
        self.road_life = pd.read_csv(ROAD_LIFE, encoding="utf-8-sig").set_index(["縣市", "鄉鎮市區", "路段"])

        # 成交物件座標：地圖點選時反查縣市與行政區
        geo = pd.read_csv(GEOCODED, encoding="utf-8-sig", usecols=["編號", "x_3826", "y_3826", "lon", "lat"])
        geo = geo.merge(self.data[["編號", "縣市", "鄉鎮市區", "土地位置建物門牌"]], on="編號", how="inner")
        geo["路段"] = geo.pop("土地位置建物門牌").map(extract_road)
        self.geo = geo
        self.geo_admin = geo[["縣市", "鄉鎮市區"]].to_numpy()
        self.tree_geo = cKDTree(geo[["x_3826", "y_3826"]].to_numpy(float))
        self._init_mrt_menu()

    # ---------- 選單選項 ----------
    def districts(self, city: str) -> list[str]:
        d = self.data[self.data["縣市"] == city]
        return d["鄉鎮市區"].value_counts().index.tolist()

    def roads(self, city: str, district: str) -> list[str]:
        sub = self.road_df[(self.road_df["縣市"] == city) & (self.road_df["鄉鎮市區"] == district)]
        return sub["路段"].tolist()

    # ---------- 捷運站選單 ----------
    # 選項值一律用「縣市|站名」當作車站代號，跨區、跨縣市選站時才找得到正確位置
    def _init_mrt_menu(self) -> None:
        """同名站合併為一筆（台北車站、板橋…），並計算周邊 500 m 成交筆數供排序。"""
        n500 = self.tree_geo.query_ball_point(self.mrt_xy, MRT_RANK_RADIUS_M, return_length=True)
        rows = []
        for (city, name), s in self.mrt.assign(n500=n500).groupby(["city", "station_name"], sort=False):
            lines: list[str] = []
            for ls in s["lines"]:
                lines += [x for x in ls.split(";") if x not in lines]
            i = s.index[0]  # 位置沿用第一筆，與舊版估價位置一致
            rows.append({"key": f"{city}|{name}", "city": city, "district": s["district"].iloc[0],
                         "name": name, "lines": lines, "codes": s["station_codes"].str.cat(sep=";").split(";"),
                         "x": float(self.mrt_xy[i, 0]), "y": float(self.mrt_xy[i, 1]),
                         "n500": int(s["n500"].max())})
        self.stations = pd.DataFrame(rows).set_index("key", drop=False)
        present = {ln for ls in self.stations["lines"] for ln in ls}
        self.mrt_line_names = [ln for ln in MRT_LINE_ORDER if ln in present]

    def station_key(self, value: str | None) -> str | None:
        """把選單值轉回車站代號：Streamlit 回呼裡拿到的可能是顯示文字（站名（路線）· 區），站名在雙北不重複。"""
        if not value:
            return None
        if value in self.stations.index:
            return value
        name = value.split("|")[-1].split("（")[0].split(" · ")[0].strip()
        hit = self.stations.index[self.stations["name"] == name]
        return hit[0] if len(hit) else None

    def station_label(self, key: str, city: str | None = None, with_lines: bool = True) -> str:
        """選單顯示文字：站名（路線）· 所在區，區名一律顯示；車站在其他縣市時再加註縣市。"""
        r = self.stations.loc[key]
        text = r["name"]
        if with_lines:
            text += f"（{'、'.join(short_line(x) for x in r['lines'])}）"
        text += ("· " if with_lines else " · ") + r["district"]
        if city is not None and r["city"] != city:
            text += f"（{r['city']}）"
        return text

    def mrt_nearby(self, city: str, district: str) -> list[str]:
        """行政區內的站＋隔壁區但離本區成交物件很近的站，依周邊成交量排序；區內沒有站時列最近 5 站。"""
        st = self.stations
        pts = self.geo.loc[(self.geo["縣市"] == city) & (self.geo["鄉鎮市區"] == district), ["x_3826", "y_3826"]]
        inside = (st["city"] == city) & (st["district"] == district)
        if len(pts) == 0:
            return st[inside].sort_values("n500", ascending=False).index.tolist()
        d, _ = cKDTree(pts.to_numpy(float)).query(st[["x", "y"]].to_numpy(float))
        keep = inside.to_numpy() | (d < MRT_NEARBY_EDGE_M)
        sub = st[keep] if keep.any() else st.iloc[np.argsort(d)[:MRT_NEARBY_FALLBACK_N]]
        return sub.sort_values("n500", ascending=False).index.tolist()

    def mrt_line(self, line: str) -> list[str]:
        """某條路線的車站，依停靠順序（車站代碼）排列。"""
        prefix = MRT_LINE_CODE[line]
        out = []
        for key, r in self.stations.iterrows():
            if line not in r["lines"]:
                continue
            for c in r["codes"]:
                m = re.fullmatch(rf"{prefix}(\d+)([A-Z]?)", c)  # 支線站代碼如 R22A、G03A
                if m:
                    out.append(((int(m.group(1)), m.group(2)), key))
                    break
        return [k for _, k in sorted(out)]

    def mrt_all(self) -> list[str]:
        """全部車站（每站一次），常用的站排前面。"""
        return self.stations.sort_values("n500", ascending=False).index.tolist()

    def resolve_location(
        self, city: str, district: str, mode: str, selection: str | None = None
    ) -> dict:
        """回傳 {x_3826, y_3826, lat, lon, label, mode}；找不到選項時回退到行政區典型位置。"""
        if mode == "路段" and selection:
            sub = self.road_df[
                (self.road_df["縣市"] == city)
                & (self.road_df["鄉鎮市區"] == district)
                & (self.road_df["路段"] == selection)
            ]
            if len(sub):
                r = sub.iloc[0]
                return {"x_3826": float(r["x_3826"]), "y_3826": float(r["y_3826"]),
                        "lat": float(r["lat"]), "lon": float(r["lon"]),
                        "label": f"{city}{district}{selection}", "mode": "路段", "road": selection}

        if mode in ("鄰近捷運站", "捷運站") and selection:
            # 選項值為「縣市|站名」；也接受舊格式「站名（路線）」（以目前縣市查找）
            st_city, st_name = selection.split("|", 1) if "|" in selection else (city, selection.split("（")[0])
            sub = self.mrt[(self.mrt["city"] == st_city) & (self.mrt["station_name"] == st_name)]
            if len(sub):
                idx = sub.index[0]
                return {"x_3826": float(self.mrt_xy[idx, 0]), "y_3826": float(self.mrt_xy[idx, 1]),
                        "lat": float(self.mrt.at[idx, "lat"]), "lon": float(self.mrt.at[idx, "lon"]),
                        "label": f"捷運{st_name}站周邊", "mode": "捷運站", "station": f"{st_city}|{st_name}"}

        pt = self.dist_coords.get((city, district)) or {"x_3826": 304000.0, "y_3826": 2770000.0,
                                                        "lon": 121.54, "lat": 25.04}
        return {"x_3826": float(pt["x_3826"]), "y_3826": float(pt["y_3826"]),
                "lat": float(pt["lat"]), "lon": float(pt["lon"]),
                "label": f"{city}{district}（典型位置）", "mode": "全區典型位置"}

    def locate(self, lat: float, lon: float) -> dict | None:
        """地圖點選：由經緯度反查縣市／行政區（取最近的成交物件）；附近沒有租屋資料時回傳 None。"""
        x, y = wgs84_to_twd97(np.array([lon]), np.array([lat]))
        d, i = self.tree_geo.query([float(x[0]), float(y[0])], k=1)
        if d > LOCATE_MAX_M:
            return None
        city, district = self.geo_admin[int(i)]
        return {"x_3826": float(x[0]), "y_3826": float(y[0]), "lat": float(lat), "lon": float(lon),
                "city": str(city), "district": str(district), "label": f"{city}{district}（地圖點選）",
                "mode": "地圖點選"}

    def pois_near(self, lat: float, lon: float, radius_m: float = 500.0) -> pd.DataFrame:
        """地圖顯示用：某點周邊的生活機能設施點位（附與該點的距離）。"""
        x, y = wgs84_to_twd97(np.array([lon]), np.array([lat]))
        pt = np.array([float(x[0]), float(y[0])])
        idx = self.tree_poi.query_ball_point(pt, r=radius_m)
        sub = self.poi.iloc[idx][["category", "name", "lat", "lon", "x_3826", "y_3826"]].copy()
        sub["dist_m"] = np.hypot(sub["x_3826"] - pt[0], sub["y_3826"] - pt[1])
        return sub.drop(columns=["x_3826", "y_3826"])

    def road_points(self, city: str, district: str, road: str) -> pd.DataFrame:
        """地圖顯示用：某路段沿線的歷史成交物件座標。"""
        g = self.geo
        return g[(g["縣市"] == city) & (g["鄉鎮市區"] == district) & (g["路段"] == road)][["lat", "lon"]]

    # ---------- 生活機能 ----------
    def _pct(self, col: str, v: float) -> int:
        """v 在全部成交物件中的百分位（0–100）。"""
        return int(np.clip(np.searchsorted(self.life_ref[col], v, side="right") - 1, 0, 100))

    @staticmethod
    def _level(p: int, words: tuple = ("熱鬧", "普通", "較少")) -> str:
        return words[0] if p >= 70 else words[1] if p >= 30 else words[2]

    def life_features(self, loc: dict, city: str, district: str) -> tuple[dict, dict]:
        """回傳 (模型輸入用 17 項生活機能特徵, 畫面顯示摘要)。路段模式改用整條路沿線物件的統計值。"""
        mode = loc.get("mode")
        key = (city, district, loc.get("road", ""))
        if mode == "路段" and key in self.road_life.index:
            r = self.road_life.loc[key]
            feats = {c: float(r[c]) for c in self.life_cols}
            rng = lambda c: (float(r[f"{c}_p10"]), float(r[f"{c}_p90"]))  # noqa: E731
            s_lo, s_hi = rng("life_score_500m")
            summary = {
                "kind": "road", "n": int(r["筆數"]),
                "pct": (self._pct("life_score_500m", s_lo), self._pct("life_score_500m", s_hi)),
                "food": self._level(self._pct("life_food_500m", feats["life_food_500m"])),
                "pharm": self._level(self._pct("life_pharm_500m", feats["life_pharm_500m"]), ENOUGH),
                "bank": self._level(self._pct("life_bank_500m", feats["life_bank_500m"]), ENOUGH),
                "conv": rng("life_conv_dist_m"), "super": rng("life_super_dist_m"),
                "market": rng("life_market_dist_m"),
            }
            return feats, summary

        coords = np.array([[loc["x_3826"], loc["y_3826"]]], dtype=float)
        feats = build_life_features(coords, self.poi).iloc[0].astype(float).to_dict()
        if mode == "全區典型位置":
            return feats, {"kind": "district"}
        summary = {
            "kind": "point",
            "pct": self._pct("life_score_500m", feats["life_score_500m"]),
            "food": self._level(self._pct("life_food_500m", feats["life_food_500m"])),
            "pharm": self._level(self._pct("life_pharm_500m", feats["life_pharm_500m"]), ENOUGH),
            "bank": self._level(self._pct("life_bank_500m", feats["life_bank_500m"]), ENOUGH),
            "conv": feats["life_conv_dist_m"], "super": feats["life_super_dist_m"],
            "market": feats["life_market_dist_m"], "by_station": mode == "捷運站",
        }
        return feats, summary

    def options(self, col: str) -> list[str]:
        return self.data[col].value_counts().index.tolist()

    def market_type(self, district: str) -> str | None:
        if district in self.clusters.index:
            r = self.clusters.loc[district]
            if r["群"] != 0:
                return str(r["市場類型"])
            reason = r.get("未分群原因")
            if isinstance(reason, str) and reason:
                reason = reason.replace("筆數 < 100", "成交不足 100 筆")
                return f"未分群（{reason}）"  # 例如瑞芳：缺少套房成交
        return None

    def submarket_cells_near(self, lat: float, lon: float, radius_m: float = 1200.0) -> pd.DataFrame:
        """回傳畫面中心周邊 radius_m 內的 250 m 微區位次市場網格（供地圖繪製）。"""
        if self.tree_sub250 is None or self.sub_250m.empty:
            return pd.DataFrame()
        x, y = wgs84_to_twd97(np.array([lon]), np.array([lat]))
        idx = self.tree_sub250.query_ball_point([float(x[0]), float(y[0])], r=radius_m)
        if not idx:
            return self.sub_250m.iloc[:0]
        return self.sub_250m.iloc[idx]

    def submarket_info(self, x_3826: float, y_3826: float, district: str) -> dict:
        """查詢任意雙北座標所屬的 250 m 微區位次市場；若樣本不足則降回 1 km 或回傳低樣本提示。"""
        cid_250 = f"{int(np.floor(x_3826 / 250))}_{int(np.floor(y_3826 / 250))}"
        cid_1km = f"{int(np.floor(x_3826 / 1000))}_{int(np.floor(y_3826 / 1000))}"

        nearest_info: dict = {}
        if self.tree_sub250 is not None and not self.sub_250m.empty:
            d_near, i_near = self.tree_sub250.query([x_3826, y_3826], k=1)
            nr = self.sub_250m.iloc[int(i_near)]
            nearest_info = {
                "nearest_m": int(round(float(d_near))),
                "nearest_name": str(nr["微區名稱"]),
                "nearest_roads": str(nr["主要路段"]),
                "nearest_dist": str(nr["行政區"]),
            }

        if not self.sub_250m_idx.empty and cid_250 in self.sub_250m_idx.index:
            r = self.sub_250m_idx.loc[cid_250]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            sub6_id = int(r["次市場"])
            return {
                "status": "fine_250m",
                "cid": cid_250,
                "micro_name": str(r["微區名稱"]),
                "micro_color": str(r["微區顏色"]),
                "sub6_id": sub6_id,
                "sub6_name": str(r["次市場名稱"]),
                "prem": float(r["區位溢價"]),
                "obj": float(r["物件條件"]),
                "rent": float(r["每坪月租"]),
                "n": int(r["筆數"]),
                "studio": float(r["套房比例"]),
                "age": float(r["屋齡"]),
                "mrt_m": float(r["捷運距離"]),
                "roads": str(r["主要路段"]),
                "district_zones": int(self._dist_zone_cnt.get(district, 1)),
            }

        if not self.sub_1km.empty and cid_1km in self.sub_1km.index:
            r = self.sub_1km.loc[cid_1km]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            sub6_id = int(r["次市場"])
            return {
                "status": "coarse_1km",
                "cid": cid_1km,
                "sub6_id": sub6_id,
                "sub6_name": SUBMARKET_6_NAMES.get(sub6_id, "零星／未分群"),
                "micro_color": SUBMARKET_6_COLORS.get(sub6_id, "#78716c"),
                "prem": float(r["區位溢價"]),
                "obj": float(r["物件條件"]),
                "rent": float(r["每坪月租"]),
                "n": int(r["筆數"]),
                "studio": float(r["套房比例"]) * 100.0,
                "age": float(r["屋齡"]),
                "mrt_m": float(r["捷運距離"]),
                **nearest_info,
            }

        return {
            "status": "insufficient",
            "district_market": self.market_type(district),
            **nearest_info,
        }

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

        # 取得估價位置：地圖點選直接帶座標（dict），其他方式由選單解析
        loc = row.get("位置")
        if not isinstance(loc, dict):
            loc = self.resolve_location(
                row["縣市"], row["鄉鎮市區"],
                row.get("定位方式", "全區典型位置"),
                row.get("位置選擇"),
            )
        # 即時計算 31 項交通／醫療／學區特徵 ＋ 17 項生活機能特徵
        sp, nearby = self.compute_spatial_dict(loc["x_3826"], loc["y_3826"], row)
        nearby["location_label"] = loc["label"]
        life, life_summary = self.life_features(loc, row["縣市"], row["鄉鎮市區"])
        row.update(sp)
        row.update(life)
        return pd.DataFrame([row])[self.cat_cols + self.num_cols], nearby, life_summary, loc

    def check(self, x: dict, asking_rent: float | None = None) -> CheckResult:
        X, nearby, life, loc = self.build_row(x)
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
        return CheckResult(pred, low, high, verdict, gap, self.explain(X), nearby, life, loc)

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
            if col.startswith("life_"):
                return LIFE_GROUP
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
