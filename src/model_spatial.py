"""空間特徵工程模型比較：Random Forest vs XGBoost（含 Spatial GroupKFold 與 SHAP 分析）。

用法（在專案根目錄）：
    python src/model_spatial.py

輸入：data/processed/rentals_features.csv
輸出：
    reports/model_spatial_results.txt          完整比較指標、Spatial GroupKFold 與 SHAP 檢核
    reports/figures/spatial_01_model_compare.png
    reports/figures/spatial_02_shap_importance.png
    reports/figures/spatial_03_shap_beeswarm.png
    models/xgb_rent_spatial.joblib             加入空間特徵後之最終 XGBoost 模型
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
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from eda import BLUE, GRAY, INK2, ORANGE, SURFACE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_features.csv"
FIG = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "model_spatial_results.txt"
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
KNN_NUM = [
    "spatial_knn_500m_log_unit_rent",
    "spatial_knn_500m_log_count",
    "rel_area_ratio_500m",
]

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["租賃日期"])
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    # 1km x 1km 空間網格 ID（供 Spatial GroupKFold 使用）
    df["grid_1km"] = (
        (df["x_3826"] // 1000).astype(int).astype(str)
        + "_"
        + (df["y_3826"] // 1000).astype(int).astype(str)
    )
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


def fig_compare(res_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    labels = res_df["特徵組"].unique().tolist()
    x = np.arange(len(labels))
    w = 0.34
    rf_vals = [res_df[(res_df["模型"] == "Random Forest") & (res_df["特徵組"] == l)]["測試 MAPE"].iloc[0] * 100 for l in labels]
    xgb_vals = [res_df[(res_df["模型"] == "XGBoost") & (res_df["特徵組"] == l)]["測試 MAPE"].iloc[0] * 100 for l in labels]

    b1 = ax.bar(x - w / 2, rf_vals, width=w, color=BLUE, label="Random Forest")
    b2 = ax.bar(x + w / 2, xgb_vals, width=w, color=ORANGE, label="XGBoost")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("2026Q3 測試集 MAPE（%，越低越好）")
    ax.set_ylim(0, max(rf_vals + xgb_vals) + 2.2)
    ax.set_title("空間特徵工程對 Random Forest 與 XGBoost 的測試集 MAPE 改善")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, "spatial_01_model_compare.png")


def shap_analysis(pipe: Pipeline, X_te: pd.DataFrame) -> None:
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

    say("\n== SHAP 特徵重要性 Top 20（XGBoost 全四階段空間模型，測試集抽 3,000 筆） ==")
    for rank, (f, v) in enumerate(imp.head(20).items(), start=1):
        say(f"  {rank:>2}. {f:<32} 平均影響 ±{np.expm1(v):.2%}")

    say("\n== 空間與交互二元特徵 SHAP 方向檢核（控制其他條件後，有 − 無 對每坪月租影響） ==")
    check_cols = [
        "mrt_core_350m", "mrt_sub_700m", "mrt_nearest_is_interchange",
        "hsr_core_500m", "hsr_commute_2km",
        "hosp_donut_penalty", "hosp_golden_ring", "hosp_teaching_corridor", "med_center_golden_ring",
        "top_elem_noise_100m", "top_elem_golden_ring", "in_top_jh_zone", "univ_core_500m",
        "feat_jh_arbitrage", "feat_elem_family",
    ]
    for f in check_cols:
        if f in Xs.columns:
            s = pd.Series(sv[:, Xs.columns.get_loc(f)], index=Xs.index)
            n_on = int((Xs[f] == 1).sum())
            if n_on >= 5:
                on, off = s[Xs[f] == 1].mean(), s[Xs[f] == 0].mean()
                say(f"  {f:<28} (n={n_on:>4})  {np.expm1(on - off):+.2%}")

    # 圖 1：Top 15 SHAP 長條圖
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.barh(range(len(top)), np.expm1(top.values) * 100, color=BLUE, height=0.62)
    for i, v in enumerate(top.values):
        ax.text(np.expm1(v) * 100 + 0.18, i, f"±{np.expm1(v):.1%}", va="center", fontsize=8.8, color=INK2)
    ax.set_yticks(range(len(top)), top.index)
    ax.set_xlabel("平均 |SHAP|（每坪月租變動 %）")
    ax.set_title("加入空間特徵後影響租金最大的前 15 項特徵（XGBoost SHAP）")
    ax.grid(axis="y", visible=False)
    _save(fig, "spatial_02_shap_importance.png")

    # 圖 2：SHAP Beeswarm（前 15 個數值/空間特徵）
    keep = [c for c in imp.index if c in Xs.columns][:15]
    plt.figure()
    shap.summary_plot(
        sv[:, [Xs.columns.get_loc(c) for c in keep]],
        Xs[keep],
        show=False,
        max_display=15,
        plot_size=(8.5, 6.0),
    )
    fig = plt.gcf()
    fig.axes[0].set_title("空間與房屋特徵值高低如何推升或壓低租金（SHAP，log 尺度）", loc="left", fontweight="bold")
    _save(fig, "spatial_03_shap_beeswarm.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()

    usable = df["極端每坪月租"] == 0
    is_test = df["租賃季"] == TEST_QUARTER
    train = df[usable & ~is_test].reset_index(drop=True)
    test = df[usable & is_test].reset_index(drop=True)
    say(f"訓練集 {len(train):,} 筆（2023Q3–2026Q2）／測試集 {len(test):,} 筆（{TEST_QUARTER}）")
    say(f"空間網格數（1km x 1km）：訓練集 {train['grid_1km'].nunique()} 格\n")

    feature_sets = [
        ("1. Baseline (原始特徵)", BASE_NUM),
        ("2. + 交通/醫療/學區 & 交互", BASE_NUM + POI_NUM),
        ("3. + 全四階段 (含 OOF KNN)", BASE_NUM + POI_NUM + KNN_NUM),
    ]

    rows = []
    fitted_full = {}
    for fs_name, num_cols in feature_sets:
        cols = CAT_COLS + num_cols
        for mdl_name in ("Random Forest", "XGBoost"):
            t0 = time.time()
            pipe = make_pipe(mdl_name, num_cols)
            pipe.fit(train[cols], train["log每坪月租"])
            p_te = pipe.predict(test[cols])
            m_te = calc_metrics(test["月租金"].to_numpy(), np.exp(p_te) * test["坪數"].to_numpy())
            elapsed = time.time() - t0
            rows.append({
                "特徵組": fs_name,
                "模型": mdl_name,
                "特徵數": len(cols),
                "測試 MAE": m_te["MAE"],
                "測試 MAPE": m_te["MAPE"],
                "測試 R²": m_te["R²"],
                "秒數": elapsed,
            })
            say(f"  {fs_name:<26} | {mdl_name:<14} | Test MAE {m_te['MAE']:>6,.0f} 元 | Test MAPE {m_te['MAPE']:.2%} | Test R² {m_te['R²']:.4f} ({elapsed:.1f}s)")
            if fs_name.startswith("3."):
                fitted_full[mdl_name] = pipe

    res_df = pd.DataFrame(rows)
    say("\n== Random Forest vs XGBoost 測試集比較表（2026Q3） ==")
    fmt = res_df.copy()
    fmt["測試 MAE"] = fmt["測試 MAE"].map("{:,.0f} 元".format)
    fmt["測試 MAPE"] = fmt["測試 MAPE"].map("{:.2%}".format)
    fmt["測試 R²"] = fmt["測試 R²"].map("{:.4f}".format)
    fmt["秒數"] = fmt["秒數"].map("{:.1f}".format)
    say(fmt.to_string(index=False))

    # 5-fold Random CV & 5-fold Spatial GroupKFold (1km grid) on Full 4-Stage XGBoost & RF
    full_cols = CAT_COLS + BASE_NUM + POI_NUM + KNN_NUM
    say("\n== 5-Fold 交叉驗證（Random KFold vs 1km 空間網格 GroupKFold，全四階段特徵） ==")
    kf = KFold(5, shuffle=True, random_state=SEED)
    gkf = GroupKFold(5)

    for mdl_name in ("Random Forest", "XGBoost"):
        # Random 5-fold CV
        t0 = time.time()
        p_oof_rand = cross_val_predict(make_pipe(mdl_name, BASE_NUM + POI_NUM + KNN_NUM),
                                       train[full_cols], train["log每坪月租"], cv=kf, n_jobs=1)
        m_rand = calc_metrics(train["月租金"].to_numpy(), np.exp(p_oof_rand) * train["坪數"].to_numpy())
        # Spatial GroupKFold (1km grid) — use POI+Interactions only to evaluate pure unseen-grid spatial generalization
        # and also Full 4-Stage
        p_oof_sp = cross_val_predict(make_pipe(mdl_name, BASE_NUM + POI_NUM),
                                     train[CAT_COLS + BASE_NUM + POI_NUM], train["log每坪月租"],
                                     cv=gkf, groups=train["grid_1km"], n_jobs=1)
        m_sp = calc_metrics(train["月租金"].to_numpy(), np.exp(p_oof_sp) * train["坪數"].to_numpy())
        say(f"  {mdl_name:<14} | Random 5-Fold CV: MAE {m_rand['MAE']:>6,.0f} 元, MAPE {m_rand['MAPE']:.2%}, R² {m_rand['R²']:.4f} | "
            f"Spatial 1km GroupKFold (POI): MAE {m_sp['MAE']:>6,.0f} 元, MAPE {m_sp['MAPE']:.2%}, R² {m_sp['R²']:.4f} ({time.time()-t0:.0f}s)")

        if mdl_name == "XGBoost":
            # 80% 合理租金區間覆蓋率檢核
            resid = (train["log每坪月租"] - p_oof_rand).groupby(train["出租型態"])
            q = resid.quantile(list(INTERVAL)).unstack()
            p_te_xgb = fitted_full["XGBoost"].predict(test[full_cols])
            lo_te = p_te_xgb + test["出租型態"].map(q[INTERVAL[0]]).to_numpy()
            hi_te = p_te_xgb + test["出租型態"].map(q[INTERVAL[1]]).to_numpy()
            cov = ((test["log每坪月租"] >= lo_te) & (test["log每坪月租"] <= hi_te)).mean()
            say(f"\n== XGBoost 空間模型 80% 合理區間測試集覆蓋率：{cov:.1%} ==")

            # 儲存空間版最終模型
            final = make_pipe("XGBoost", BASE_NUM + POI_NUM + KNN_NUM)
            all_ok = df[usable]
            final.fit(all_ok[full_cols], all_ok["log每坪月租"])
            joblib.dump({
                "pipeline": final,
                "interval_log_quantiles": q,
                "cat_cols": CAT_COLS,
                "num_cols": BASE_NUM + POI_NUM + KNN_NUM,
                "model_name": "XGBoost_Spatial_4Stage",
            }, MODEL_DIR / "xgb_rent_spatial.joblib")
            say(f"已儲存空間版最終模型：models/xgb_rent_spatial.joblib（以全部 {len(all_ok):,} 筆重新訓練）")

    # 圖表與 SHAP
    fig_compare(res_df)
    shap_analysis(fitted_full["XGBoost"], test[full_cols])

    REPORT.write_text("\n".join(log), encoding="utf-8")
    say(f"\n已輸出完整報告：{REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
