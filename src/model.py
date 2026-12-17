"""租金預測模型：線性迴歸（Ridge）基準 vs Random Forest vs XGBoost，並做 SHAP 解釋。

用法（在專案根目錄）：
    python src/model.py

輸入：data/processed/rentals_clean.csv
輸出：
    reports/model_results.txt          CV 與測試集指標、區間覆蓋率、SHAP 排行
    reports/figures/model_*.png        模型比較、預測 vs 實際、SHAP 圖
    data/processed/predictions.csv     每筆的預測值與合理區間（供異常偵測用）
    models/xgb_rent.joblib             用全部資料重新訓練的最終模型（供租金檢查工具用）

設計：
- 預測目標是 log(每坪月租)，預測後乘回坪數得到月租金；指標一律在「月租金」尺度上計算。
- 測試集＝最新一季（2026Q3），訓練集上做 5-fold 交叉驗證。
- 標記為極端每坪月租的案件不進訓練，但仍會得到預測值（異常偵測要用）。
- 合理租金區間：用訓練集 out-of-fold 殘差的 10/90 百分位（依出租型態分開），
  在測試集檢查實際覆蓋率是否接近 80%。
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from eda import BLUE, GRAY, INK2, ORANGE, SEQ_BLUE, SURFACE  # 共用 EDA 的字型與配色設定

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_clean.csv"
FIG = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "model_results.txt"
PRED = ROOT / "data" / "processed" / "predictions.csv"
MODEL_DIR = ROOT / "models"

TEST_QUARTER = "2026Q3"
MIN_DISTRICT_N = 30
SEED = 42
INTERVAL = (0.10, 0.90)

CAT_COLS = ["行政區", "出租型態", "建物型態", "租賃住宅服務"]
NUM_COLS = [
    "坪數", "屋齡", "樓層", "總樓層數", "樓層比", "房", "廳", "衛",
    "有隔間", "有管理組織", "附傢俱", "有電梯", "有管理員",
    "設備數", "設備_冷氣", "設備_熱水器", "設備_洗衣機", "設備_冰箱", "設備_網路", "設備_有線電視", "設備_瓦斯",
    "租期月數", "月份序",
    "續租", "多人共同承租", "租金含管理費", "租金含稅", "含增建或未登記", "僅租部分面積",
    "社會住宅包租代管", "面積含車位",
]

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


# ---------- 資料 ----------
def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["租賃日期"])
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    df["log每坪月租"] = np.log(df["每坪月租"])
    say(f"合併樣本 <{MIN_DISTRICT_N} 的行政區：{', '.join(small)}")
    return df


def preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                              sparse_output=False), CAT_COLS),
        ("num", Pipeline(num_steps), NUM_COLS),
    ], verbose_feature_names_out=False)


def make_models() -> dict[str, Pipeline]:
    return {
        "線性迴歸（Ridge）": Pipeline([("prep", preprocessor(scale=True)), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([("prep", preprocessor(scale=False)),
                                   ("model", RandomForestRegressor(
                                       n_estimators=200, min_samples_leaf=3, max_features=0.4,
                                       n_jobs=-1, random_state=SEED))]),
        "XGBoost": Pipeline([("prep", preprocessor(scale=False)),
                             ("model", XGBRegressor(
                                 n_estimators=800, learning_rate=0.05, max_depth=8,
                                 subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
                                 reg_lambda=1.0, tree_method="hist", n_jobs=-1,
                                 random_state=SEED))]),
    }


def metrics(y_rent: np.ndarray, p_rent: np.ndarray) -> dict[str, float]:
    return {"MAE": mean_absolute_error(y_rent, p_rent),
            "MAPE": mean_absolute_percentage_error(y_rent, p_rent),
            "R²": r2_score(y_rent, p_rent)}


# ---------- 主流程 ----------
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()

    usable = df["極端每坪月租"] == 0
    is_test = df["租賃季"] == TEST_QUARTER
    train = df[usable & ~is_test].reset_index(drop=True)
    test = df[usable & is_test].reset_index(drop=True)
    say(f"訓練集 {len(train):,} 筆（2023Q3–2026Q2）／測試集 {len(test):,} 筆（{TEST_QUARTER}）")
    say(f"特徵：類別 {len(CAT_COLS)} 個、數值 {len(NUM_COLS)} 個；目標 log(每坪月租)")
    say()

    X_tr, y_tr = train[CAT_COLS + NUM_COLS], train["log每坪月租"]
    X_te = test[CAT_COLS + NUM_COLS]
    kf = KFold(5, shuffle=True, random_state=SEED)

    rows, oof, test_pred, fitted = [], {}, {}, {}
    for name, pipe in make_models().items():
        t0 = time.time()
        p_oof = cross_val_predict(pipe, X_tr, y_tr, cv=kf, n_jobs=1)
        cv = metrics(train["月租金"], np.exp(p_oof) * train["坪數"])
        # 各 fold 的 MAPE，看穩定度
        fold_mape = [mean_absolute_percentage_error(
            train["月租金"].iloc[idx], np.exp(p_oof[idx]) * train["坪數"].iloc[idx])
            for _, idx in kf.split(X_tr)]
        pipe.fit(X_tr, y_tr)
        p_te = pipe.predict(X_te)
        te = metrics(test["月租金"], np.exp(p_te) * test["坪數"])
        oof[name], test_pred[name], fitted[name] = p_oof, p_te, pipe
        rows.append({"模型": name,
                     "CV MAE": cv["MAE"], "CV MAPE": cv["MAPE"], "CV MAPE 標準差": np.std(fold_mape),
                     "CV R²": cv["R²"],
                     "測試 MAE": te["MAE"], "測試 MAPE": te["MAPE"], "測試 R²": te["R²"],
                     "秒數": time.time() - t0})
        say(f"  {name:<14} CV MAPE {cv['MAPE']:.1%}  測試 MAPE {te['MAPE']:.1%}  R² {te['R²']:.3f}  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows).set_index("模型")
    say()
    say("== 模型比較（月租金尺度；CV＝訓練集 5-fold，測試＝最新一季） ==")
    fmt = res.copy()
    for c in ["CV MAPE", "CV MAPE 標準差", "測試 MAPE"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    for c in ["CV MAE", "測試 MAE"]:
        fmt[c] = fmt[c].map("{:,.0f} 元".format)
    for c in ["CV R²", "測試 R²"]:
        fmt[c] = fmt[c].map("{:.3f}".format)
    fmt["秒數"] = fmt["秒數"].map("{:.0f}".format)
    say(fmt.to_string())

    # RF 與 XGBoost 的 MAPE 只差約 0.1 個百分點（等於平手）；XGBoost 的 MAE、R² 較好、
    # 訓練較快、模型檔小，且 SHAP 也用它解釋，所以採用 XGBoost 作為最終模型。
    best = "XGBoost"
    say(f"\n採用模型：{best}（MAPE 與 RF 相近，MAE/R² 較佳，與 SHAP 解釋一致）")
    say(f"目標測試 MAPE < 20%：{'達成' if res.loc[best, '測試 MAPE'] < 0.20 else '未達成'}")

    # 各出租型態 / 社宅的測試誤差
    te_rent = np.exp(test_pred[best]) * test["坪數"]
    test = test.assign(預測月租=te_rent, APE=(te_rent - test["月租金"]).abs() / test["月租金"])
    say("\n== 最佳模型測試集 MAPE 分組 ==")
    say(test.groupby("出租型態")["APE"].agg(["size", "mean"]).rename(
        columns={"size": "筆數", "mean": "MAPE"}).assign(MAPE=lambda t: t["MAPE"].map("{:.1%}".format)).to_string())
    say(test.groupby(["縣市", "社會住宅包租代管"])["APE"].mean().map("{:.1%}".format).to_string())

    # ---------- 合理租金區間 ----------
    resid = (y_tr - oof[best]).groupby(train["出租型態"])
    q = resid.quantile(list(INTERVAL)).unstack()
    lo_te = test_pred[best] + test["出租型態"].map(q[INTERVAL[0]]).to_numpy()
    hi_te = test_pred[best] + test["出租型態"].map(q[INTERVAL[1]]).to_numpy()
    covered = (test["log每坪月租"] >= lo_te) & (test["log每坪月租"] <= hi_te)
    say(f"\n== 合理租金區間（OOF 殘差 {INTERVAL[0]:.0%}/{INTERVAL[1]:.0%} 百分位，依出租型態） ==")
    say(f"目標覆蓋率 {INTERVAL[1] - INTERVAL[0]:.0%}，測試集實際覆蓋率 {covered.mean():.1%}")
    width = (np.exp(hi_te) - np.exp(lo_te)) * test["坪數"]
    say(f"區間寬度中位數 {width.median():,.0f} 元（約為預測月租的 {(width / te_rent).median():.0%}）")
    say("各出租型態區間（相對預測值）：")
    for t, r in q.iterrows():
        say(f"  {t:<10} {np.exp(r[INTERVAL[0]]) - 1:+.0%} ~ {np.exp(r[INTERVAL[1]]) - 1:+.0%}")

    # ---------- 圖：模型比較、預測 vs 實際 ----------
    fig_compare(res)
    fig_pred_vs_actual(test)

    # ---------- SHAP ----------
    shap_analysis(fitted["XGBoost"], X_te)

    # ---------- 全部案件的預測（供異常偵測） ----------
    # 訓練集用 OOF，其餘（測試集與極端值）用訓練集模型預測
    df["預測log每坪"] = np.nan
    df.loc[usable & ~is_test, "預測log每坪"] = oof[best]
    rest = ~(usable & ~is_test)
    df.loc[rest, "預測log每坪"] = fitted[best].predict(df.loc[rest, CAT_COLS + NUM_COLS])
    df["預測月租"] = np.exp(df["預測log每坪"]) * df["坪數"]
    df["合理下限"] = np.exp(df["預測log每坪"] + df["出租型態"].map(q[INTERVAL[0]])) * df["坪數"]
    df["合理上限"] = np.exp(df["預測log每坪"] + df["出租型態"].map(q[INTERVAL[1]])) * df["坪數"]
    df["殘差比"] = df["月租金"] / df["預測月租"] - 1
    df["預測來源"] = np.where(usable & ~is_test, "OOF", np.where(is_test & usable, "測試集", "極端值"))
    out = df[["編號", "行政區", "出租型態", "租賃日期", "月租金", "預測月租", "合理下限", "合理上限",
              "殘差比", "預測來源"]].copy()
    for c in ["預測月租", "合理下限", "合理上限"]:
        out[c] = out[c].round(0)
    out["殘差比"] = out["殘差比"].round(4)
    out.to_csv(PRED, index=False, encoding="utf-8-sig")
    say(f"\n已輸出每筆預測：{PRED.relative_to(ROOT).as_posix()}")

    # ---------- 最終模型：全部可用資料重訓 ----------
    final = make_models()[best]
    all_ok = df[usable]
    final.fit(all_ok[CAT_COLS + NUM_COLS], all_ok["log每坪月租"])
    joblib.dump({"pipeline": final, "interval_log_quantiles": q, "cat_cols": CAT_COLS,
                 "num_cols": NUM_COLS, "model_name": best}, MODEL_DIR / "xgb_rent.joblib")
    say(f"已儲存最終模型：models/xgb_rent.joblib（{best}，以全部 {len(all_ok):,} 筆重新訓練）")

    REPORT.write_text("\n".join(log), encoding="utf-8")


def fig_compare(res: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names = res.index.tolist()
    y = np.arange(len(names))
    ax.barh(y - 0.18, res["CV MAPE"] * 100, height=0.34, color=BLUE, label="5-fold CV")
    ax.barh(y + 0.18, res["測試 MAPE"] * 100, height=0.34, color=ORANGE, label=f"測試集（{TEST_QUARTER}）")
    for yi, (a, b) in enumerate(zip(res["CV MAPE"], res["測試 MAPE"])):
        ax.text(a * 100 + 0.3, yi - 0.18, f"{a:.1%}", va="center", fontsize=9, color=INK2)
        ax.text(b * 100 + 0.3, yi + 0.18, f"{b:.1%}", va="center", fontsize=9, color=INK2)
    ax.axvline(20, color=GRAY, linestyle="--", linewidth=1.2)
    ax.text(20.3, len(names) - 0.55, "目標 20%", color=INK2, fontsize=9)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("MAPE（%，越低越好）")
    ax.set_title("樹模型明顯優於線性迴歸")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, "model_01_compare.png")


def fig_pred_vs_actual(test: pd.DataFrame) -> None:
    d = test[(test["月租金"] <= 80_000) & (test["預測月租"] <= 80_000)]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    hb = ax.hexbin(d["預測月租"] / 1000, d["月租金"] / 1000, gridsize=50, cmap=SEQ_BLUE, mincnt=2,
                   bins="log", linewidths=0.2, edgecolors=SURFACE)
    ax.plot([0, 80], [0, 80], color=ORANGE, linewidth=1.5, label="預測 = 實際")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 80)
    ax.set_xlabel("預測月租（千元）")
    ax.set_ylabel("實際月租（千元）")
    ax.set_title(f"測試集（{TEST_QUARTER}）預測 vs 實際")
    ax.legend(frameon=False, loc="upper left")
    fig.colorbar(hb, ax=ax, label="筆數（對數）")
    ax.grid(False)
    _save(fig, "model_02_pred_vs_actual.png")


def shap_analysis(pipe: Pipeline, X_te: pd.DataFrame) -> None:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    sample = X_te.sample(min(3000, len(X_te)), random_state=SEED)
    Xs = pd.DataFrame(prep.transform(sample), columns=prep.get_feature_names_out(), index=sample.index)
    sv = shap.TreeExplainer(model).shap_values(Xs)

    # 把 one-hot 與缺值指標合併回原始特徵
    def origin(col: str) -> str:
        for c in CAT_COLS:
            if col.startswith(c + "_"):
                return c
        return col.replace("missingindicator_", "")
    groups = pd.Series([origin(c) for c in Xs.columns], index=Xs.columns)
    grouped = pd.DataFrame(sv, columns=Xs.columns).T.groupby(groups.values).sum().T
    imp = grouped.abs().mean().sort_values(ascending=False)

    say("\n== SHAP 特徵重要性（XGBoost，測試集抽 3,000 筆；log 尺度，≈ 平均影響百分比） ==")
    for f, v in imp.head(15).items():
        say(f"  {f:<12} 平均影響 ±{np.expm1(v):.1%}")

    # 二元特徵：有 vs 無 的平均 SHAP（控制其他變數後的效果）
    say("\n== 控制其他條件後，各條件對每坪月租的平均效果（SHAP，有 − 無） ==")
    for f in ["社會住宅包租代管", "附傢俱", "有電梯", "有管理員", "續租", "租金含管理費", "多人共同承租", "設備_洗衣機"]:
        if f in Xs.columns:
            s = pd.Series(sv[:, Xs.columns.get_loc(f)], index=Xs.index)
            on, off = s[Xs[f] == 1].mean(), s[Xs[f] == 0].mean()
            say(f"  {f:<10} {np.expm1(on - off):+.1%}")
    # 屋齡效果
    a = pd.Series(sv[:, Xs.columns.get_loc("屋齡")], index=Xs.index)
    bins = pd.cut(Xs["屋齡"], [0, 10, 20, 30, 40, 50, 100])
    say("  屋齡分組平均 SHAP：" + "，".join(f"{b}: {np.expm1(v):+.1%}" for b, v in a.groupby(bins, observed=True).mean().items()))

    # 圖 1：分組重要性長條
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(range(len(top)), np.expm1(top.values) * 100, color=BLUE, height=0.6)
    for i, v in enumerate(top.values):
        ax.text(np.expm1(v) * 100 + 0.2, i, f"±{np.expm1(v):.1%}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(top)), top.index)
    ax.set_xlabel("平均 |SHAP|（每坪月租變動 %）")
    ax.set_title("影響租金最大的條件（SHAP）")
    ax.grid(axis="y", visible=False)
    _save(fig, "model_03_shap_importance.png")

    # 圖 2：SHAP beeswarm（數值與二元特徵）
    keep = [c for c in imp.index if c in Xs.columns][:12]
    plt.figure()
    shap.summary_plot(sv[:, [Xs.columns.get_loc(c) for c in keep]], Xs[keep], show=False,
                      max_display=12, plot_size=(8, 5.5))
    fig = plt.gcf()
    fig.axes[0].set_title("各特徵值高低如何推升或壓低租金（SHAP，log 尺度）", loc="left", fontweight="bold")
    _save(fig, "model_04_shap_beeswarm.png")

    # 圖 3：屋齡、坪數的 SHAP 依賴
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, f in zip(axes, ["屋齡", "坪數"]):
        x = Xs[f]
        y = np.expm1(sv[:, Xs.columns.get_loc(f)]) * 100
        ax.scatter(x, y, s=6, alpha=0.25, color=BLUE, linewidths=0)
        ax.axhline(0, color=GRAY, linewidth=1)
        ax.set_xlabel(f)
        ax.set_title(f"{f}對每坪月租的影響")
    axes[0].set_ylabel("SHAP（每坪月租 %）")
    axes[1].set_xlim(0, 80)
    _save(fig, "model_05_shap_dependence.png")


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


if __name__ == "__main__":
    main()
