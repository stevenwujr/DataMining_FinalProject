"""探索性分析（EDA）：讀清理後資料，輸出圖表與數字摘要。

用法（在專案根目錄）：
    python src/eda.py

輸入：data/processed/rentals_clean.csv（先跑 src/preprocess.py）
輸出：
    reports/figures/eda_*.png
    reports/eda_summary.txt
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_clean.csv"
FIG = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "eda_summary.txt"

# ---------- 樣式（dataviz 參考色盤；分類色依固定順序取用） ----------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
CITY_COLOR = {"臺北市": BLUE, "新北市": ORANGE}
TYPE_ORDER = ["整棟(戶)出租", "獨立套房", "分租套房", "分租雅房", "分層出租"]
DIVERGING = LinearSegmentedColormap.from_list("div", [ORANGE, "#efeeea", BLUE])
SEQ_BLUE = LinearSegmentedColormap.from_list("seq", ["#eef4fc", BLUE, "#0d3a73"])

plt.rcParams.update({
    # Windows 用微軟正黑體；macOS 沒有，依序改用蘋方、黑體（避免中文變方塊）
    "font.family": ["Microsoft JhengHei", "PingFang TC", "Heiti TC", "sans-serif"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 10, "lines.linewidth": 2, "figure.dpi": 110, "savefig.dpi": 160,
})

summary: list[str] = []


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    summary.append(f"[圖] reports/figures/{name}")


def section(title: str) -> None:
    summary.append("")
    summary.append(f"== {title} ==")


# ---------- 各圖 ----------
def fig_type_distribution(df):
    """1. 各出租型態的每坪月租分布。"""
    types = [t for t in TYPE_ORDER if t in df["出租型態"].unique()]
    data = [df.loc[df["出租型態"] == t, "每坪月租"] for t in types]
    fig, ax = plt.subplots(figsize=(8, 4))
    bp = ax.boxplot(data, orientation="horizontal", showfliers=False, widths=0.55, patch_artist=True,
                    medianprops=dict(color=INK, linewidth=2),
                    whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for b in bp["boxes"]:
        b.set(facecolor=BLUE, alpha=0.35, edgecolor=BLUE)
    ax.set_yticks(range(1, len(types) + 1),
                  [f"{t}\n(n={len(d):,})" for t, d in zip(types, data)])
    ax.invert_yaxis()
    ax.set_xlabel("每坪月租（元）")
    ax.set_title("每坪月租依出租型態差很多：雅房每坪最貴、整戶最便宜")
    ax.grid(axis="y", visible=False)
    save(fig, "eda_01_type_distribution.png")

    section("各出租型態")
    g = df.groupby("出租型態").agg(筆數=("月租金", "size"), 月租中位數=("月租金", "median"),
                               坪數中位數=("坪數", "median"), 每坪月租中位數=("每坪月租", "median"))
    summary.append(g.reindex(types).round(1).to_string())


def fig_district_box(df):
    """2. 各行政區每坪月租（整戶），含同區離散程度——回應期中回饋的『同地段差異』。"""
    d = df[df["出租型態"] == "整棟(戶)出租"]
    stats = d.groupby(["縣市", "鄉鎮市區"])["每坪月租"].agg(
        n="size", median="median",
        q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75))
    stats["IQR/中位數"] = (stats["q3"] - stats["q1"]) / stats["median"]
    stats = stats[stats["n"] >= 30].sort_values("median", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 10))
    for i, ((city, dist), r) in enumerate(stats.iterrows()):
        vals = d.loc[(d["縣市"] == city) & (d["鄉鎮市區"] == dist), "每坪月租"]
        p10, p90 = vals.quantile([0.1, 0.9])
        c = CITY_COLOR[city]
        ax.plot([p10, p90], [i, i], color=c, alpha=0.35, linewidth=2, solid_capstyle="round")
        ax.plot([r.q1, r.q3], [i, i], color=c, linewidth=7, solid_capstyle="round")
        ax.plot(r["median"], i, "o", ms=8, color=SURFACE, mec=INK, mew=1.5)
    ax.set_yticks(range(len(stats)), [f"{d}（{int(n):,}）" for (_, d), n in zip(stats.index, stats["n"])])
    ax.invert_yaxis()
    ax.set_xlabel("每坪月租（元）　粗線＝25–75 百分位　細線＝10–90 百分位　圓點＝中位數")
    ax.set_title("各行政區整戶每坪月租：中山、大同、大安最貴，市中心同區差距也最大")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=c, linewidth=7, label=k) for k, c in CITY_COLOR.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    save(fig, "eda_02_district_rent.png")

    section("各行政區整戶每坪月租（n>=30，依中位數排序）")
    summary.append(stats.round(2).to_string())
    small = d.groupby(["縣市", "鄉鎮市區"]).size()
    summary.append(f"整戶樣本 <30 的行政區（建模時合併）：{', '.join(f'{b}({n})' for (a, b), n in small[small < 30].items())}")


def fig_age(df):
    """3. 屋齡 vs 每坪月租（5 年分組中位數）。"""
    d = df.dropna(subset=["屋齡"]).copy()
    d["屋齡組"] = (d["屋齡"] // 5 * 5).clip(upper=60)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for t, c in zip(["整棟(戶)出租", "獨立套房", "分租套房"], [BLUE, ORANGE, AQUA]):
        g = d[d["出租型態"] == t].groupby("屋齡組")["每坪月租"].agg(["median", "size"])
        g = g[g["size"] >= 30]
        ax.plot(g.index, g["median"], color=c, marker="o", ms=6, mec=SURFACE, mew=1.5, label=t)
        ax.annotate(t, (g.index[-1], g["median"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("屋齡（年，5 年一組；60＝60 年以上）")
    ax.set_ylabel("每坪月租中位數（元）")
    ax.set_title("屋齡與每坪月租不是直線關係：中年屋最便宜，老屋反而回升（多在市中心）")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(-2, 70)
    save(fig, "eda_03_age.png")

    section("屋齡與每坪月租（Spearman 相關，各型態）")
    for t in TYPE_ORDER[:3]:
        s = d[d["出租型態"] == t]
        summary.append(f"  {t}: ρ = {s['屋齡'].corr(s['每坪月租'], method='spearman'):.3f}")


def fig_size(df):
    """4. 坪數 vs 月租金（整戶，hexbin）。"""
    d = df[(df["出租型態"] == "整棟(戶)出租") & (df["坪數"] <= 80) & (df["月租金"] <= 100_000)]
    fig, ax = plt.subplots(figsize=(7, 5))
    hb = ax.hexbin(d["坪數"], d["月租金"] / 1000, gridsize=45, cmap=SEQ_BLUE, mincnt=3, bins="log",
                   linewidths=0.2, edgecolors=SURFACE)
    g = d.assign(b=(d["坪數"] // 5 * 5 + 2.5)).groupby("b")["月租金"].median() / 1000
    ax.plot(g.index, g.values, color=ORANGE, marker="o", ms=6, mec=SURFACE, mew=1.5, label="每 5 坪中位數")
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("筆數（對數尺度）", color=INK2)
    ax.set_xlabel("坪數")
    ax.set_ylabel("月租金（千元）")
    ax.set_title("整戶：坪數越大租金越高，但每多一坪的邊際租金遞減")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(False)
    save(fig, "eda_04_size_vs_rent.png")


def fig_binary(df):
    """5. 有/無各項條件時的每坪月租中位數（分型態比較，避免組成差異）。"""
    feats = ["附傢俱", "有電梯", "有管理員", "社會住宅包租代管", "續租", "租金含管理費", "多人共同承租"]
    types = ["整棟(戶)出租", "獨立套房"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    rows = []
    for ax, t in zip(axes, types):
        d = df[df["出租型態"] == t]
        for i, f in enumerate(feats):
            m1 = d.loc[d[f] == 1, "每坪月租"].median()
            m0 = d.loc[d[f] == 0, "每坪月租"].median()
            n1 = int((d[f] == 1).sum())
            rows.append((t, f, n1, m0, m1, m1 / m0 - 1))
            ax.plot([m0, m1], [i, i], color=GRAY, linewidth=2, zorder=1)
            ax.plot(m0, i, "o", ms=9, color=ORANGE, mec=SURFACE, mew=2, zorder=2)
            ax.plot(m1, i, "o", ms=9, color=BLUE, mec=SURFACE, mew=2, zorder=2)
            ax.annotate(f"{m1 / m0 - 1:+.0%}", (max(m0, m1), i), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK2)
        ax.set_title(t)
        ax.set_xlabel("每坪月租中位數（元）")
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.15)
    axes[0].set_yticks(range(len(feats)), feats)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=BLUE, label="有"),
               plt.Line2D([], [], marker="o", ls="", ms=9, color=ORANGE, label="無")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False)
    fig.suptitle("各條件「有 vs 無」的每坪月租差距（百分比＝有比無高多少）",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    save(fig, "eda_05_binary_features.png")

    section("有/無條件的每坪月租中位數（未控制其他變數，僅描述）")
    t = pd.DataFrame(rows, columns=["出租型態", "條件", "有的筆數", "無_中位數", "有_中位數", "差距"])
    t["差距"] = t["差距"].map("{:+.1%}".format)
    summary.append(t.round(0).to_string(index=False))


def fig_social(df):
    """6. 社宅包租代管 vs 一般：同區比較（整戶）——回應期中回饋的補助問題。"""
    d = df[df["出租型態"] == "整棟(戶)出租"]
    g = d.groupby(["縣市", "鄉鎮市區", "社會住宅包租代管"])["每坪月租"].agg(["median", "size"]).unstack()
    g = g[(g[("size", 0)] >= 20) & (g[("size", 1)] >= 20)]
    g = g.sort_values(("median", 0), ascending=False)
    gap = g[("median", 1)] / g[("median", 0)] - 1

    fig, ax = plt.subplots(figsize=(8, 9))
    for i, ((_, r), gp) in enumerate(zip(g.iterrows(), gap)):
        ax.plot([r[("median", 1)], r[("median", 0)]], [i, i], color=GRAY, linewidth=2, zorder=1)
        ax.plot(r[("median", 0)], i, "o", ms=8, color=BLUE, mec=SURFACE, mew=2, zorder=2)
        ax.plot(r[("median", 1)], i, "o", ms=8, color=ORANGE, mec=SURFACE, mew=2, zorder=2)
        ax.annotate(f"{gp:+.0%}", (r[("median", 0)], i), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(g)), [d for _, d in g.index])
    ax.invert_yaxis()
    ax.set_xlabel("整戶每坪月租中位數（元）")
    ax.set_title("同一行政區內，社宅包租代管的租金明顯較低")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=BLUE, label="一般租約"),
               plt.Line2D([], [], marker="o", ls="", ms=8, color=ORANGE, label="社宅包租代管")]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    ax.grid(axis="y", visible=False)
    save(fig, "eda_06_social_housing.png")

    section("社宅包租代管占比（依縣市）")
    summary.append(df.groupby("縣市")["社會住宅包租代管"].mean().map("{:.1%}".format).to_string())
    section("同區整戶：社宅 vs 一般每坪月租差距（兩組各 >=20 筆的區）")
    summary.append(f"  差距中位數 {gap.median():+.1%}，範圍 {gap.min():+.1%} ~ {gap.max():+.1%}")


def fig_trend(df):
    """7. 每季每坪月租中位數走勢（整戶），分縣市小圖、社宅/一般兩線。"""
    d = df[df["出租型態"] == "整棟(戶)出租"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, city in zip(axes, ["臺北市", "新北市"]):
        for flag, c, lab in [(0, BLUE, "一般租約"), (1, ORANGE, "社宅包租代管")]:
            g = d[(d["縣市"] == city) & (d["社會住宅包租代管"] == flag)].groupby("租賃季")["每坪月租"].agg(["median", "size"])
            g = g[g["size"] >= 50]
            ax.plot(range(len(g)), g["median"], color=c, marker="o", ms=5, mec=SURFACE, mew=1.2, label=lab)
            ax.set_xticks(range(len(g)), [q.replace("Q", "\nQ") for q in g.index], fontsize=8)
        ax.set_title(city)
    axes[0].set_ylabel("整戶每坪月租中位數（元）")
    handles = [plt.Line2D([], [], color=BLUE, marker="o", label="一般租約"),
               plt.Line2D([], [], color=ORANGE, marker="o", label="社宅包租代管")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False)
    fig.suptitle("租金隨時間緩步上升：建模時要放入成交時間，測試集用最新一季",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    save(fig, "eda_07_trend.png")

    section("每年整戶每坪月租中位數")
    summary.append(d.groupby(["縣市", "租賃年"])["每坪月租"].median().round(0).unstack().to_string())


def fig_corr(df):
    """8. 數值特徵 Spearman 相關熱圖。"""
    cols = ["每坪月租", "月租金", "坪數", "屋齡", "樓層", "總樓層數", "樓層比", "房", "廳", "衛",
            "附傢俱", "有電梯", "有管理員", "設備數", "租期月數", "社會住宅包租代管", "續租"]
    c = df[cols].astype(float).corr(method="spearman")
    shown = c.mask(np.eye(len(cols), dtype=bool))  # 對角線留白
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(shown, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = c.iloc[i, j]
            if abs(v) >= 0.3 and i != j:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color=SURFACE if abs(v) > 0.6 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman ρ")
    ax.set_title("數值特徵相關性（只標 |ρ| ≥ 0.3）")
    save(fig, "eda_08_correlation.png")

    section("各特徵與每坪月租的 Spearman 相關（依絕對值排序）")
    s = c["每坪月租"].drop("每坪月租")
    summary.append(s.reindex(s.abs().sort_values(ascending=False).index).round(3).to_string())


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["租賃日期"])
    summary.append(f"資料：{len(df):,} 筆（含 {int(df['極端每坪月租'].sum()):,} 筆極端值標記，EDA 用中位數，不受影響）")

    fig_type_distribution(df)
    fig_district_box(df)
    fig_age(df)
    fig_size(df)
    fig_binary(df)
    fig_social(df)
    fig_trend(df)
    fig_corr(df)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
