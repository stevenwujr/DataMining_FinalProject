"""五步驟時空特徵模型（Spatio-Temporal Tree Pipeline）：
1. Hybrid Detrending（線性趨勢外推 + 樹模型殘差學習）
2. 週期性季節特徵與時空交互作用項（結合交通、醫療、學區 POI）
3. 嚴格過去導向之滾動市場基準（行政區 Lag-1Q、YoY 動能、近 12 個月 500m 空間 KNN）
4. 指數時間衰減樣本權重（18 個月半衰期）
5. 季度滾動擴展視窗驗證（Quarterly Walk-Forward CV）＋ 2026Q3 測試集三方比較：
   - Model A：Baseline（原始 35 特徵）
   - Model B：昨日空間模型（+ 交通/醫療/學區與交互特徵，66 特徵）
   - Model C：今日五步驟時空模型（整合全部空間 POI + 時序五步驟）

用法（在專案根目錄）：
    python src/model_spatiotemporal.py
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from eda import AQUA, BLUE, GRAY, INK, INK2, ORANGE, SURFACE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_features.csv"
FIG = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "model_spatiotemporal_results.txt"
MODEL_DIR = ROOT / "models"

TEST_QUARTER = "2026Q3"
WALK_FORWARD_VAL_QUARTERS = ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]
MIN_DISTRICT_N = 30
SEED = 42
HALF_LIFE_MONTHS = 18.0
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
TS_NUM = [
    # Step 2: Cyclical seasonality & spatio-temporal interactions
    "month_sin", "month_cos", "quarter_sin", "quarter_cos",
    "is_q3_peak", "is_q1_lny",
    "feat_q3_student_suite", "feat_q3_univ_suite", "feat_q3_hosp_suite", "feat_q1q2_jh_zone",
    # Step 3: Strictly past-only rolling/lagged anchors
    "district_lag1q_log_rent", "district_yoy_momentum",
    "spatial_knn_500m_last12m_log_rent", "spatial_knn_500m_last12m_log_count",
    "rel_area_ratio_last12m",
]

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


def quarter_to_int(q_str: str) -> int:
    yr, q = q_str.split("Q")
    return int(yr) * 4 + int(q)


def build_spatiotemporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """建立步驟 2（週期性季節與時空交互）與步驟 3（嚴格過去導向滾動基準）特徵。"""
    df = df.copy()
    df["q_idx"] = df["租賃季"].map(quarter_to_int)
    month = df["租賃日期"].dt.month
    quarter = df["租賃日期"].dt.quarter

    # --- Step 2: Cyclical seasonality & Spatio-Temporal Interactions ---
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    df["quarter_sin"] = np.sin(2 * np.pi * quarter / 4.0)
    df["quarter_cos"] = np.cos(2 * np.pi * quarter / 4.0)
    df["is_q3_peak"] = (quarter == 3).astype(np.int8)
    df["is_q1_lny"] = month.isin([1, 2]).astype(np.int8)

    is_suite = df["出租型態"].astype(str).str.contains("套房|雅房").astype(np.int8)
    df["feat_q3_student_suite"] = (df["is_q3_peak"] * is_suite).astype(np.int8)
    df["feat_q3_univ_suite"] = (df["is_q3_peak"] * is_suite * df["univ_core_500m"]).astype(np.int8)
    df["feat_q3_hosp_suite"] = (df["is_q3_peak"] * is_suite * df["hosp_teaching_corridor"]).astype(np.int8)
    df["feat_q1q2_jh_zone"] = (quarter.isin([1, 2]).astype(np.int8) * df["in_top_jh_zone"]).astype(np.int8)

    # --- Step 3: Strictly Past-Only Rolling / Lagged Market Anchors ---
    # 僅使用非極端值案件計算過去行情，嚴防未來洩漏
    ok = df[df["極端每坪月租"] == 0]
    q_dist_med = (
        ok.groupby(["q_idx", "行政區", "出租型態"])["log每坪月租"]
        .median()
        .to_dict()
    )
    q_city_med = (
        ok.groupby(["q_idx", "縣市", "出租型態"])["log每坪月租"]
        .median()
        .to_dict()
    )
    q_global_med = ok.groupby("q_idx")["log每坪月租"].median().to_dict()

    def lookup_lag(q_target: int, dist: str, city: str, rtype: str) -> float:
        for dq in (0, -1, -2):  # 若前一季該組合無資料，往更早一季回退
            qt = q_target + dq
            val = q_dist_med.get((qt, dist, rtype))
            if val is not None:
                return val
            val = q_city_med.get((qt, city, rtype))
            if val is not None:
                return val
            val = q_global_med.get(qt)
            if val is not None:
                return val
        return np.nan

    lag1 = np.empty(len(df), dtype=np.float64)
    yoy = np.empty(len(df), dtype=np.float64)
    for i, (qi, dist, city, rt) in enumerate(zip(df["q_idx"], df["行政區"], df["縣市"], df["出租型態"])):
        v1 = lookup_lag(qi - 1, dist, city, rt)
        v5 = lookup_lag(qi - 5, dist, city, rt)
        lag1[i] = v1
        yoy[i] = (v1 - v5) if (not np.isnan(v1) and not np.isnan(v5)) else np.nan
    df["district_lag1q_log_rent"] = np.round(lag1, 5)
    df["district_yoy_momentum"] = np.round(yoy, 5)

    # 近 12 個月（嚴格過去 4 季：[q-4, q-1]）半徑 500m 同出租型態空間 KNN
    n = len(df)
    knn_log_rent = np.full(n, np.nan, dtype=np.float64)
    knn_cnt = np.zeros(n, dtype=np.int32)
    knn_area = np.full(n, np.nan, dtype=np.float64)

    coords = df[["x_3826", "y_3826"]].to_numpy(dtype=np.float64)
    log_ur = df["log每坪月租"].to_numpy(dtype=np.float64)
    area = df["坪數"].to_numpy(dtype=np.float64)
    rtype_arr = df["出租型態"].to_numpy()
    q_arr = df["q_idx"].to_numpy()
    usable_arr = (df["極端每坪月租"] == 0).to_numpy()

    unique_qs = sorted(np.unique(q_arr))
    for q in unique_qs:
        q_mask = (q_arr == q)
        ref_mask = usable_arr & (q_arr >= q - 4) & (q_arr <= q - 1)
        if not np.any(ref_mask):
            continue
        q_indices = np.where(q_mask)[0]
        ref_indices = np.where(ref_mask)[0]

        for rt_val in np.unique(rtype_arr[q_indices]):
            qi_sub = q_indices[rtype_arr[q_indices] == rt_val]
            ri_sub = ref_indices[rtype_arr[ref_indices] == rt_val]
            if len(ri_sub) == 0:
                continue
            tree = cKDTree(coords[ri_sub])
            nbs_list = tree.query_ball_point(coords[qi_sub], r=500.0)
            r_lr = log_ur[ri_sub]
            r_ar = area[ri_sub]
            for qi_i, nbs in zip(qi_sub, nbs_list):
                cnt = len(nbs)
                knn_cnt[qi_i] = cnt
                if cnt >= 3:
                    knn_log_rent[qi_i] = float(np.median(r_lr[nbs]))
                    knn_area[qi_i] = float(np.median(r_ar[nbs]))

    # 若過去 12 個月半徑 500m 鄰居不足 3 筆，回退至同行政區 Lag-1Q 行情
    fallback_mask = np.isnan(knn_log_rent)
    knn_log_rent[fallback_mask] = df.loc[fallback_mask, "district_lag1q_log_rent"].to_numpy()

    df["spatial_knn_500m_last12m_log_rent"] = np.round(knn_log_rent, 5)
    df["spatial_knn_500m_last12m_log_count"] = np.round(np.log1p(knn_cnt), 4)
    df["rel_area_ratio_last12m"] = np.round(
        area / np.where(np.isnan(knn_area), np.nanmedian(area), np.maximum(knn_area, 1.0)),
        4,
    )
    return df


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["租賃日期"])
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    df = build_spatiotemporal_features(df)
    return df


class HybridDetrendedRegressor:
    """步驟 1 + 步驟 4：線性時間趨勢（依縣市/行政區）+ 指數時間衰減權重之樹模型殘差學習。"""

    def __init__(self, model_type: str, num_cols: list[str], use_detrend: bool, use_decay: bool):
        self.model_type = model_type
        self.num_cols = num_cols
        self.use_detrend = use_detrend
        self.use_decay = use_decay
        self.trend_pipe: Pipeline | None = None
        self.tree_pipe: Pipeline | None = None

    def _trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        t = df["月份序"].to_numpy(dtype=float)
        is_tp = (df["縣市"] == "臺北市").astype(float).to_numpy()
        return pd.DataFrame({
            "行政區": df["行政區"].to_numpy(),
            "月份序": t,
            "台北_x_月份序": is_tp * t,
        })

    def _make_tree(self) -> Pipeline:
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                  sparse_output=False), CAT_COLS),
            ("num", SimpleImputer(strategy="median", add_indicator=True), self.num_cols),
        ], verbose_feature_names_out=False)
        if self.model_type == "Random Forest":
            mdl = RandomForestRegressor(
                n_estimators=200, min_samples_leaf=3, max_features=0.4,
                n_jobs=-1, random_state=SEED,
            )
        elif self.model_type == "XGBoost":
            mdl = XGBRegressor(
                n_estimators=800, learning_rate=0.05, max_depth=8,
                subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
                reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=SEED,
            )
        else:
            raise ValueError(self.model_type)
        return Pipeline([("prep", prep), ("model", mdl)])

    def fit(self, df_tr: pd.DataFrame, y_tr: np.ndarray) -> "HybridDetrendedRegressor":
        target = y_tr.copy()
        if self.use_detrend:
            tf = self._trend_features(df_tr)
            self.trend_pipe = Pipeline([
                ("prep", ColumnTransformer([
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["行政區"]),
                    ("num", StandardScaler(), ["月份序", "台北_x_月份序"]),
                ])),
                ("ridge", Ridge(alpha=10.0)),
            ])
            self.trend_pipe.fit(tf, y_tr)
            target = y_tr - self.trend_pipe.predict(tf)

        self.tree_pipe = self._make_tree()
        X_tr = df_tr[CAT_COLS + self.num_cols]
        if self.use_decay:
            months_ago = df_tr["月份序"].max() - df_tr["月份序"].to_numpy(dtype=float)
            sw = np.exp(-np.log(2.0) * months_ago / HALF_LIFE_MONTHS)
            self.tree_pipe.fit(X_tr, target, model__sample_weight=sw)
        else:
            self.tree_pipe.fit(X_tr, target)
        return self

    def predict(self, df_te: pd.DataFrame) -> np.ndarray:
        pred = self.tree_pipe.predict(df_te[CAT_COLS + self.num_cols])
        if self.use_detrend and self.trend_pipe is not None:
            pred = pred + self.trend_pipe.predict(self._trend_features(df_te))
        return pred


def calc_metrics(y_rent: np.ndarray, p_rent: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(y_rent, p_rent),
        "MAPE": mean_absolute_percentage_error(y_rent, p_rent),
        "R²": r2_score(y_rent, p_rent),
    }


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


def plot_comparisons(test_df: pd.DataFrame, wf_df: pd.DataFrame) -> None:
    # 圖 1：三組模型在 Walk-Forward CV 與 2026Q3 Test 的 MAPE 比較
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=True)
    configs = test_df["方案"].unique().tolist()
    x = np.arange(len(configs))
    w = 0.34

    for ax, metric_title, df_src, col in [
        (axes[0], "Quarterly Walk-Forward CV（2025Q3–2026Q2 平均）", wf_df, "WF平均MAPE"),
        (axes[1], "2026Q3 測試集（最新一季 Holdout）", test_df, "測試 MAPE"),
    ]:
        rf_v = [df_src[(df_src["方案"] == c) & (df_src["模型"] == "Random Forest")][col].iloc[0] * 100 for c in configs]
        xg_v = [df_src[(df_src["方案"] == c) & (df_src["模型"] == "XGBoost")][col].iloc[0] * 100 for c in configs]
        b1 = ax.bar(x - w / 2, rf_v, width=w, color=BLUE, label="Random Forest")
        b2 = ax.bar(x + w / 2, xg_v, width=w, color=ORANGE, label="XGBoost")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, color=INK2)
        ax.set_xticks(x, [c.replace(" (", "\n(") for c in configs], fontsize=9)
        ax.set_title(metric_title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("MAPE（%，越低越好）")
    axes[0].set_ylim(0, max(test_df["測試 MAPE"].max(), wf_df["WF平均MAPE"].max()) * 100 + 2.4)
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Baseline vs. 昨日空間模型 vs. 今日五步驟時空模型（Random Forest & XGBoost）", fontsize=13.5, fontweight="bold", y=1.02)
    _save(fig, "spatiotemporal_01_compare.png")


def plot_walkforward_quarters(q_records: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), sharey=True)
    quarters = ["2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
    palette = {
        "A. Baseline (原始特徵)": (GRAY, "--", "o"),
        "B. 昨日空間模型 (POI+交互)": (BLUE, "-", "s"),
        "C. 今日五步驟時空模型": (ORANGE, "-", "^"),
    }
    for ax, mdl in zip(axes, ("Random Forest", "XGBoost")):
        sub = q_records[q_records["模型"] == mdl]
        for plan, (col, ls, mk) in palette.items():
            p_sub = sub[sub["方案"] == plan].set_index("季度").loc[quarters]
            ax.plot(quarters, p_sub["MAPE"] * 100, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6, label=plan)
        ax.axvline(3.5, color=GRAY, linestyle=":", linewidth=1.1)
        ax.text(3.55, ax.get_ylim()[0] + 0.2, "Holdout\nTest", fontsize=8.5, color=INK2)
        ax.set_title(f"{mdl} 各季滾動驗證與 2026Q3 表現", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("預測季度")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("月租金 MAPE（%，越低越好）")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.8)
    fig.suptitle("季度擴展視窗驗證（Walk-Forward）：各季預測誤差追蹤", fontsize=13.5, fontweight="bold", y=1.02)
    _save(fig, "spatiotemporal_02_walkforward.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()
    usable = df["極端每坪月租"] == 0
    df_ok = df[usable].reset_index(drop=True)

    say(f"可用案件總數：{len(df_ok):,} 筆（2023Q3–2026Q3）")
    say(f"季度滾動驗證（Walk-Forward CV）：{', '.join(WALK_FORWARD_VAL_QUARTERS)}；最終測試集：{TEST_QUARTER}\n")

    plans = [
        ("A. Baseline (原始特徵)", BASE_NUM, False, False),
        ("B. 昨日空間模型 (POI+交互)", BASE_NUM + POI_NUM, False, False),
        ("C. 今日五步驟時空模型", BASE_NUM + POI_NUM + TS_NUM, True, True),
    ]

    # 1. Quarterly Walk-Forward CV (4 folds: 2025Q3, 2025Q4, 2026Q1, 2026Q2)
    wf_summary = []
    q_records = []
    say("== 1. 季度滾動擴展視窗驗證（Quarterly Walk-Forward CV: 2025Q3–2026Q2） ==")
    for plan_name, num_cols, use_detrend, use_decay in plans:
        for mdl_name in ("Random Forest", "XGBoost"):
            t0 = time.time()
            fold_maes, fold_mapes, fold_r2s = [], [], []
            for vq in WALK_FORWARD_VAL_QUARTERS:
                vq_int = quarter_to_int(vq)
                tr = df_ok[df_ok["q_idx"] < vq_int].reset_index(drop=True)
                va = df_ok[df_ok["q_idx"] == vq_int].reset_index(drop=True)
                reg = HybridDetrendedRegressor(mdl_name, num_cols, use_detrend, use_decay)
                reg.fit(tr, tr["log每坪月租"].to_numpy())
                p_va = reg.predict(va)
                m = calc_metrics(va["月租金"].to_numpy(), np.exp(p_va) * va["坪數"].to_numpy())
                fold_maes.append(m["MAE"])
                fold_mapes.append(m["MAPE"])
                fold_r2s.append(m["R²"])
                q_records.append({"方案": plan_name, "模型": mdl_name, "季度": vq, "MAE": m["MAE"], "MAPE": m["MAPE"], "R²": m["R²"]})

            wf_summary.append({
                "方案": plan_name,
                "模型": mdl_name,
                "WF平均MAE": np.mean(fold_maes),
                "WF平均MAPE": np.mean(fold_mapes),
                "WF平均R²": np.mean(fold_r2s),
                "秒數": time.time() - t0,
            })
            say(f"  {plan_name:<26} | {mdl_name:<14} | WF MAE {np.mean(fold_maes):>6,.0f} 元 | WF MAPE {np.mean(fold_mapes):.2%} | WF R² {np.mean(fold_r2s):.4f} ({time.time()-t0:.1f}s)")

    # 2. Final Holdout Test Set (2026Q3, trained on <= 2026Q2)
    test_q_int = quarter_to_int(TEST_QUARTER)
    tr_final = df_ok[df_ok["q_idx"] < test_q_int].reset_index(drop=True)
    te_final = df_ok[df_ok["q_idx"] == test_q_int].reset_index(drop=True)
    say(f"\n== 2. 最新一季測試集比較（{TEST_QUARTER}，Train={len(tr_final):,} / Test={len(te_final):,}） ==")

    test_rows = []
    best_st_models = {}
    for plan_name, num_cols, use_detrend, use_decay in plans:
        for mdl_name in ("Random Forest", "XGBoost"):
            t0 = time.time()
            reg = HybridDetrendedRegressor(mdl_name, num_cols, use_detrend, use_decay)
            reg.fit(tr_final, tr_final["log每坪月租"].to_numpy())
            p_te = reg.predict(te_final)
            m = calc_metrics(te_final["月租金"].to_numpy(), np.exp(p_te) * te_final["坪數"].to_numpy())
            elapsed = time.time() - t0
            test_rows.append({
                "方案": plan_name,
                "模型": mdl_name,
                "特徵數": len(CAT_COLS) + len(num_cols),
                "測試 MAE": m["MAE"],
                "測試 MAPE": m["MAPE"],
                "測試 R²": m["R²"],
                "秒數": elapsed,
            })
            q_records.append({"方案": plan_name, "模型": mdl_name, "季度": TEST_QUARTER, "MAE": m["MAE"], "MAPE": m["MAPE"], "R²": m["R²"]})
            say(f"  {plan_name:<26} | {mdl_name:<14} | Test MAE {m['MAE']:>6,.0f} 元 | Test MAPE {m['MAPE']:.2%} | Test R² {m['R²']:.4f} ({elapsed:.1f}s)")

            if plan_name.startswith("C."):
                best_st_models[mdl_name] = reg

    # 檢核趨勢外推修正效果（測試集預測誤差中位數：有無系統性低估）
    say("\n== 3. 2026Q3 測試集預測偏差檢核（Median Signed Error：(預測-實際)/實際，越接近 0% 越好） ==")
    for plan_name, num_cols, use_detrend, use_decay in plans:
        for mdl_name in ("Random Forest", "XGBoost"):
            reg = HybridDetrendedRegressor(mdl_name, num_cols, use_detrend, use_decay)
            reg.fit(tr_final, tr_final["log每坪月租"].to_numpy())
            p_rent = np.exp(reg.predict(te_final)) * te_final["坪數"].to_numpy()
            y_rent = te_final["月租金"].to_numpy()
            bias = float(np.median((p_rent - y_rent) / y_rent))
            say(f"  {plan_name:<26} | {mdl_name:<14} | Median Bias: {bias:+.2%}")

    # 儲存五步驟時空版 XGBoost 模型（以全部可用資料重訓）
    final_xgb = HybridDetrendedRegressor("XGBoost", BASE_NUM + POI_NUM + TS_NUM, True, True)
    final_xgb.fit(df_ok, df_ok["log每坪月租"].to_numpy())
    joblib.dump({
        "model": final_xgb,
        "cat_cols": CAT_COLS,
        "num_cols": BASE_NUM + POI_NUM + TS_NUM,
        "model_name": "XGBoost_SpatioTemporal_5Step",
    }, MODEL_DIR / "xgb_rent_spatiotemporal.joblib")
    say(f"\n已儲存五步驟時空版模型：models/xgb_rent_spatiotemporal.joblib（全部 {len(df_ok):,} 筆）")

    wf_df = pd.DataFrame(wf_summary)
    test_df = pd.DataFrame(test_rows)
    q_df = pd.DataFrame(q_records)

    plot_comparisons(test_df, wf_df)
    plot_walkforward_quarters(q_df)

    REPORT.write_text("\n".join(log), encoding="utf-8")
    say(f"已輸出完整報告：{REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
