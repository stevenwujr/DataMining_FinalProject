"""多模態特徵工程與模型比較（Model B 空間模型 ＋ 人口遷徙模組 ＋ 總經模組）。

測試 5 組對照（均同時評估 Random Forest 與 XGBoost，含 4-Fold 季度滾動驗證與 2026Q3 測試集）：
  B.  Model B（空間模型：原始 + 交通/醫療/學區 + 領域交互）
  M1. Model B + 人口與遷徙特徵（嚴格滯後 1 個月，避免當月洩漏）
  M2. Model B + 總經特徵（房貸利率、房租指數、雙北薪資，滯後 1 個月）
  M3. Model B + 完整多模態（人口遷徙 + 總經特徵）
  M4. Model B + 人口遷徙 + 房租指數平減目標（CPI Rent Index Deflation，避免樹模型外推受限）

用法（在專案根目錄）：
    python src/model_multimodal.py
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from eda import BLUE, GRAY, INK, INK2, ORANGE, SURFACE

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "model_multimodal_results.txt"

TEST_QUARTER = "2026Q3"
WALK_FORWARD_VAL_QUARTERS = ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]
MIN_DISTRICT_N = 30
SEED = 42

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
DEMO_NUM = [
    "pop_log", "households_log", "avg_household_size",
    "pop_yoy_pct", "in_migration_rate_per_1k",
    "net_migration_rate_per_1k", "net_migration_12m_rate_per_1k",
    "feat_small_hh_suite", "feat_inflow_mrt",
]
MACRO_NUM = [
    "mortgage_rate_pct", "mortgage_loan_log",
    "cpi_rent_index", "cpi_rent_yoy_pct",
    "salary_mean_10k", "salary_median_10k",
    "salary_mean_25_29_10k", "salary_mean_30_39_10k",
    "rent_index_to_salary_ratio",
]

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


def quarter_to_int(q_str: str) -> int:
    yr, q = q_str.split("Q")
    return int(yr) * 4 + int(q)


def build_multimodal_dataset() -> pd.DataFrame:
    df = pd.read_csv(PROC / "rentals_features.csv", encoding="utf-8-sig", parse_dates=["租賃日期"])
    pm = pd.read_csv(PROC / "taipei_newtaipei_pop_macro_integrated.csv", encoding="utf-8-sig")

    # 嚴格滯後 1 個月（t - 1）以避免當月尚未發布之未來資訊洩漏；2023-07 則對齊 2023-07
    pm = pm.sort_values(["city", "district", "year", "month"]).reset_index(drop=True)
    pm["in_migration_rate_per_1k"] = (pm["in_migration"] / np.maximum(pm["population"], 1) * 1000.0).round(3)
    pm["net_migration_12m_rate_per_1k"] = (pm["net_migration_12m_sum"] / np.maximum(pm["population"], 1) * 1000.0).round(3)
    pm["pop_log"] = np.log1p(pm["population"]).round(5)
    pm["households_log"] = np.log1p(pm["households"]).round(5)
    pm["mortgage_loan_log"] = np.log1p(pm["mortgage_loan_amount_m_ntd"]).round(5)
    pm["rent_index_to_salary_ratio"] = (pm["cpi_rent_index"] / np.maximum(pm["salary_median_10k"], 1.0)).round(4)

    # 保留當月 cpi_rent_index 供 M4 目標平減使用，其餘特徵皆取 t-1 滯後值
    pm["cpi_rent_index_curr"] = pm["cpi_rent_index"]
    lag_cols = [
        "pop_log", "households_log", "avg_household_size",
        "pop_yoy_pct", "in_migration_rate_per_1k",
        "net_migration_rate_per_1k", "net_migration_12m_rate_per_1k",
        "mortgage_rate_pct", "mortgage_loan_log",
        "cpi_rent_index", "cpi_rent_yoy_pct",
        "salary_mean_10k", "salary_median_10k",
        "salary_mean_25_29_10k", "salary_mean_30_39_10k",
        "rent_index_to_salary_ratio",
    ]
    pm_lag = pm.copy()
    for c in lag_cols:
        pm_lag[c] = pm_lag.groupby(["city", "district"])[c].shift(1).bfill()

    df["year_month"] = df["租賃日期"].dt.strftime("%Y-%m")
    keep_pm = ["year_month", "city", "district", "cpi_rent_index_curr"] + lag_cols
    df = df.merge(
        pm_lag[keep_pm],
        left_on=["year_month", "縣市", "鄉鎮市區"],
        right_on=["year_month", "city", "district"],
        how="left",
        validate="many_to_one",
    ).drop(columns=["city", "district"])

    # 領域多模態交互作用項
    is_suite = df["出租型態"].astype(str).str.contains("套房|雅房").astype(float)
    df["feat_small_hh_suite"] = np.round((1.0 / np.maximum(df["avg_household_size"], 1.0)) * is_suite, 4)
    df["feat_inflow_mrt"] = np.round(df["net_migration_12m_rate_per_1k"] * df["mrt_core_350m"], 4)

    # 儲存完整多模態建模資料集
    out_csv = PROC / "rentals_features_multimodal.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    say(f"已輸出完整多模態特徵資料集：{out_csv.relative_to(ROOT).as_posix()}（{len(df):,} 列 × {df.shape[1]} 欄）")

    # 建模前欄位準備
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    df["log_cpi_rent"] = np.log(df["cpi_rent_index_curr"] / 100.0)
    df["q_idx"] = df["租賃季"].map(quarter_to_int)
    return df


def make_pipe(model_type: str, num_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), CAT_COLS),
        ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ], verbose_feature_names_out=False)
    if model_type == "Random Forest":
        mdl = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, max_features=0.4,
            n_jobs=-1, random_state=SEED,
        )
    elif model_type == "XGBoost":
        mdl = XGBRegressor(
            n_estimators=800, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=SEED,
        )
    else:
        raise ValueError(model_type)
    return Pipeline([("prep", prep), ("model", mdl)])


def fit_predict(mdl_name: str, num_cols: list[str], tr: pd.DataFrame, te: pd.DataFrame, deflate: bool) -> tuple[Pipeline, np.ndarray]:
    pipe = make_pipe(mdl_name, num_cols)
    cols = CAT_COLS + num_cols
    y_tr = tr["log每坪月租"].to_numpy()
    if deflate:
        y_tr = y_tr - tr["log_cpi_rent"].to_numpy()
    pipe.fit(tr[cols], y_tr)
    p = pipe.predict(te[cols])
    if deflate:
        p = p + te["log_cpi_rent"].to_numpy()
    return pipe, p


def calc_metrics(y_rent: np.ndarray, p_rent: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(y_rent, p_rent),
        "MAPE": mean_absolute_percentage_error(y_rent, p_rent),
        "R²": r2_score(y_rent, p_rent),
        "Bias": float(np.median((p_rent - y_rent) / y_rent)),
    }


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


def plot_compare(wf_df: pd.DataFrame, te_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
    plans = te_df["方案"].unique().tolist()
    x = np.arange(len(plans))
    w = 0.35
    short_lbls = [p.split(" ", 1)[0] + "\n" + p.split(" ", 1)[1] for p in plans]

    for ax, title, src, col in [
        (axes[0], "4-Fold Quarterly Walk-Forward CV (2025Q3–2026Q2)", wf_df, "WF_MAPE"),
        (axes[1], "2026Q3 Holdout Test Set (6,133 筆)", te_df, "Test_MAPE"),
    ]:
        rf_v = [src[(src["方案"] == p) & (src["模型"] == "Random Forest")][col].iloc[0] * 100 for p in plans]
        xg_v = [src[(src["方案"] == p) & (src["模型"] == "XGBoost")][col].iloc[0] * 100 for p in plans]
        b1 = ax.bar(x - w / 2, rf_v, width=w, color=BLUE, label="Random Forest")
        b2 = ax.bar(x + w / 2, xg_v, width=w, color=ORANGE, label="XGBoost")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.3, color=INK2)
        ax.set_xticks(x, short_lbls, fontsize=8.3)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("月租金 MAPE（%，越低越好）")
    axes[0].set_ylim(9.0, max(wf_df["WF_MAPE"].max(), te_df["Test_MAPE"].max()) * 100 + 1.2)
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Model B 加上「人口遷徙」與「總經指標」之多模態效能比較", fontsize=13.5, fontweight="bold", y=1.02)
    _save(fig, "multimodal_01_compare.png")


def shap_multimodal(pipe: Pipeline, X_te: pd.DataFrame) -> None:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    sample = X_te.sample(min(3000, len(X_te)), random_state=SEED)
    Xs = pd.DataFrame(prep.transform(sample), columns=prep.get_feature_names_out(), index=sample.index)
    sv = shap.TreeExplainer(model).shap_values(Xs)

    def origin(col: str) -> str:
        for c in CAT_COLS:
            if col.startswith(c + "_"):
                return c
        return col.replace("missingindicator_", "")

    groups = pd.Series([origin(c) for c in Xs.columns], index=Xs.columns)
    grouped = pd.DataFrame(sv, columns=Xs.columns).T.groupby(groups.values).sum().T
    imp = grouped.abs().mean().sort_values(ascending=False)

    say("\n== 多模態 XGBoost（M3）新加入之人口與總經特徵 SHAP 貢獻排行 ==")
    new_set = set(DEMO_NUM + MACRO_NUM)
    for f, v in imp.items():
        if f in new_set:
            tag = "人口/遷徙" if f in DEMO_NUM else "總經"
            say(f"  [{tag:<5}] {f:<30} 平均影響 ±{np.expm1(v):.2%}")

    # 繪製新特徵 SHAP 排行圖
    new_imp = imp[[f for f in imp.index if f in new_set]].head(14)[::-1]
    colors = [BLUE if f in DEMO_NUM else ORANGE for f in new_imp.index]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.barh(range(len(new_imp)), np.expm1(new_imp.values) * 100, color=colors, height=0.62)
    for i, v in enumerate(new_imp.values):
        ax.text(np.expm1(v) * 100 + 0.05, i, f"±{np.expm1(v):.2%}", va="center", fontsize=8.8, color=INK2)
    ax.set_yticks(range(len(new_imp)), new_imp.index)
    ax.set_xlabel("平均 |SHAP|（每坪月租變動 %）")
    ax.set_title("新增人口遷徙（藍）與總經指標（橘）之 SHAP 影響力排行（XGBoost M3）")
    ax.grid(axis="y", visible=False)
    _save(fig, "multimodal_02_shap.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = build_multimodal_dataset()
    df_ok = df[df["極端每坪月租"] == 0].reset_index(drop=True)

    plans = [
        ("B. 空間模型(基準)", BASE_NUM + POI_NUM, False),
        ("M1. +人口與遷徙", BASE_NUM + POI_NUM + DEMO_NUM, False),
        ("M2. +總經指標(直接)", BASE_NUM + POI_NUM + MACRO_NUM, False),
        ("M3. +完整多模態(直接)", BASE_NUM + POI_NUM + DEMO_NUM + MACRO_NUM, False),
        ("M4. +人口+房租指數平減", BASE_NUM + POI_NUM + DEMO_NUM, True),
    ]

    # 1. Quarterly Walk-Forward CV (4 folds)
    say("\n== 1. 4-Fold Quarterly Walk-Forward CV（2025Q3–2026Q2） ==")
    wf_rows = []
    for pname, num_cols, deflate in plans:
        for mdl in ("Random Forest", "XGBoost"):
            t0 = time.time()
            maes, mapes, r2s = [], [], []
            for vq in WALK_FORWARD_VAL_QUARTERS:
                vq_int = quarter_to_int(vq)
                tr = df_ok[df_ok["q_idx"] < vq_int].reset_index(drop=True)
                va = df_ok[df_ok["q_idx"] == vq_int].reset_index(drop=True)
                _, p_va = fit_predict(mdl, num_cols, tr, va, deflate)
                m = calc_metrics(va["月租金"].to_numpy(), np.exp(p_va) * va["坪數"].to_numpy())
                maes.append(m["MAE"])
                mapes.append(m["MAPE"])
                r2s.append(m["R²"])
            wf_rows.append({
                "方案": pname, "模型": mdl,
                "WF_MAE": np.mean(maes), "WF_MAPE": np.mean(mapes), "WF_R2": np.mean(r2s),
            })
            say(f"  {pname:<22} | {mdl:<14} | WF MAE {np.mean(maes):>6,.0f} 元 | WF MAPE {np.mean(mapes):.2%} | WF R² {np.mean(r2s):.4f} ({time.time()-t0:.1f}s)")

    # 2. Final Holdout Test Set (2026Q3)
    tq_int = quarter_to_int(TEST_QUARTER)
    tr_f = df_ok[df_ok["q_idx"] < tq_int].reset_index(drop=True)
    te_f = df_ok[df_ok["q_idx"] == tq_int].reset_index(drop=True)
    say(f"\n== 2. 2026Q3 測試集比較（Train={len(tr_f):,} / Test={len(te_f):,}） ==")

    te_rows = []
    m3_xgb_pipe = None
    for pname, num_cols, deflate in plans:
        for mdl in ("Random Forest", "XGBoost"):
            t0 = time.time()
            pipe, p_te = fit_predict(mdl, num_cols, tr_f, te_f, deflate)
            m = calc_metrics(te_f["月租金"].to_numpy(), np.exp(p_te) * te_f["坪數"].to_numpy())
            te_rows.append({
                "方案": pname, "模型": mdl, "特徵數": len(CAT_COLS) + len(num_cols),
                "Test_MAE": m["MAE"], "Test_MAPE": m["MAPE"], "Test_R2": m["R²"], "Bias": m["Bias"],
            })
            say(f"  {pname:<22} | {mdl:<14} | Test MAE {m['MAE']:>6,.0f} 元 | Test MAPE {m['MAPE']:.2%} | Test R² {m['R²']:.4f} | Bias {m['Bias']:+.2%} ({time.time()-t0:.1f}s)")
            if pname.startswith("M3.") and mdl == "XGBoost":
                m3_xgb_pipe = pipe

    wf_df = pd.DataFrame(wf_rows)
    te_df = pd.DataFrame(te_rows)
    plot_compare(wf_df, te_df)
    if m3_xgb_pipe is not None:
        shap_multimodal(m3_xgb_pipe, te_f[CAT_COLS + BASE_NUM + POI_NUM + DEMO_NUM + MACRO_NUM])

    REPORT.write_text("\n".join(log), encoding="utf-8")
    say(f"\n已輸出完整報告：{REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
