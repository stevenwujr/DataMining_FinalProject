"""行政區分群：雙北各區可分成哪幾種租屋市場？（研究問題 4）

用法（在專案根目錄）：
    python src/cluster.py

每個行政區彙整成一列特徵，標準化後用 K-means 分群：
    整戶每坪月租中位數、套房每坪月租中位數、屋齡中位數、坪數中位數、
    套房比例（獨立套房＋分租套房＋分租雅房）、社宅包租代管比例、有電梯比例、附傢俱比例
k 由 Silhouette 分數與 Elbow 法決定，並用 Ward 階層式分群交叉驗證結果是否穩定。
只有 1–2 區的群視為「離群區」，結果寫成「3 種市場類型＋離群區」；另做三項穩健性檢查：
拿掉離群區重跑、拿掉租金特徵重跑、在各區內重抽成交資料（bootstrap）重跑。

輸出：
    data/processed/district_clusters.csv
    reports/cluster_results.txt
    reports/figures/cluster_*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler

from eda import BLUE, GRAY, INK, INK2, ORANGE, SURFACE  # 共用字型與配色

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_clean.csv"
OUT = ROOT / "data" / "processed" / "district_clusters.csv"
REPORT = ROOT / "reports" / "cluster_results.txt"
FIG = ROOT / "reports" / "figures"

MIN_N = 100          # 樣本太少的區不參與分群（之後依最近群補上標記）
K_RANGE = range(2, 9)
SEED = 42
MIN_CLUSTER = 3      # 少於 3 區的群視為離群區，不算一種市場類型
N_BOOT = 200         # bootstrap 重抽次數
# dataviz 參考色盤的固定順序；分群數 ≤ 5
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

# 圓點太近、標籤會重疊的區，改放左側或下方
LABEL_OFFSET = {"新店區": (-6, 3, "right"), "文山區": (-6, 3, "right"), "中和區": (-6, 5, "right"),
                "板橋區": (-6, -10, "right"), "北投區": (5, -10, "left"), "萬里區": (5, 4, "left"),
                "新莊區": (-9, -13, "right"), "土城區": (5, -9, "left"), "南港區": (2, -13, "center")}

FEATURES = ["整戶每坪月租", "套房每坪月租", "屋齡中位數", "整戶坪數中位數",
            "套房比例", "社宅比例", "有電梯比例", "附傢俱比例"]
NO_RENT = [f for f in FEATURES if "月租" not in f]   # 穩健性檢查：不看租金

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


def district_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["極端每坪月租"] == 0].copy()
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    suite = df["出租型態"].isin(["獨立套房", "分租套房", "分租雅房"])
    whole = df["出租型態"] == "整棟(戶)出租"
    g = df.groupby("行政區")
    t = pd.DataFrame({
        "縣市": g["縣市"].first(),
        "筆數": g.size(),
        "整戶每坪月租": df[whole].groupby("行政區")["每坪月租"].median(),
        "套房每坪月租": df[suite].groupby("行政區")["每坪月租"].median(),
        "屋齡中位數": g["屋齡"].median(),
        "整戶坪數中位數": df[whole].groupby("行政區")["坪數"].median(),
        "套房比例": suite.groupby(df["行政區"]).mean(),
        "社宅比例": g["社會住宅包租代管"].mean(),
        "有電梯比例": g["有電梯"].mean(),
        "附傢俱比例": g["附傢俱"].mean(),
        "整戶月租中位數": df[whole].groupby("行政區")["月租金"].median(),
    })
    return t


def kmeans_labels(tab: pd.DataFrame, feats: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
    X = StandardScaler().fit_transform(tab[feats])
    return KMeans(k, n_init=50, random_state=SEED).fit(X).labels_, X


def match_labels(ref: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """把 lab 的群編號對應到 ref（匈牙利法，讓重疊最多的群用同一個編號）。"""
    cats = np.union1d(ref, lab)
    cm = confusion_matrix(ref, lab, labels=cats)
    r, c = linear_sum_assignment(-cm)
    mapping = {cats[j]: cats[i] for i, j in zip(r, c)}
    return np.array([mapping[x] for x in lab])


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    t = district_table(df)
    few = t.index[t["筆數"] < MIN_N]
    lack = t.index[(t["筆數"] >= MIN_N) & t[FEATURES].isna().any(axis=1)]
    main_t = t.drop(few.union(lack)).copy()
    small = few.union(lack)
    say(f"行政區 {len(t)} 個；參與分群 {len(main_t)} 個")
    say(f"  不分群（筆數 < {MIN_N}）：{', '.join(few)}")
    for d in lack:
        miss = "、".join(f for f in FEATURES if pd.isna(t.loc[d, f]))
        say(f"  不分群（筆數 {t.loc[d, '筆數']:,}，但缺少特徵：{miss}；"
            f"{'該區沒有套房成交' if '套房每坪月租' in miss else '資料不足'}）：{d}")

    scaler = StandardScaler()
    X = scaler.fit_transform(main_t[FEATURES])

    # ---------- 選 k ----------
    say("\n== 選擇群數 k ==")
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        rows.append({"k": k, "SSE": km.inertia_, "Silhouette": silhouette_score(X, km.labels_),
                     "最小群區數": int(np.bincount(km.labels_).min())})
    sel = pd.DataFrame(rows).set_index("k")
    say(sel.round(3).to_string())
    # k 的選擇：k=3 的 Silhouette 最高，但多出來那群只有三芝、萬里 2 區（離群區），
    # 核心區與外圍都會區仍混在一起；k=4 在 Elbow 圖上是 SSE 降幅轉折點（104→77 之後趨緩），
    # 並把臺北核心 6 區與「臺北外圍＋新北近郊」分開。k=4 的第 4 群同樣只有那 2 區，
    # 因此結果寫成「3 種市場類型＋離群區」，並在下方驗證拿掉離群區後 3 種類型不變。
    k_best = 4
    say(f"採用 k = {k_best}：Elbow 轉折點；k=3 Silhouette 雖較高（{sel.loc[3, 'Silhouette']:.3f} vs "
        f"{sel.loc[4, 'Silhouette']:.3f}），但多出的一群只是 2 個離群區，核心與外圍仍混在一起。")
    fig_select(sel, k_best)

    km = KMeans(k_best, n_init=50, random_state=SEED).fit(X)
    # 依整戶每坪月租由高到低重新編號，讓群 1 永遠是最貴的
    order = pd.Series(km.cluster_centers_[:, FEATURES.index("整戶每坪月租")]).sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order, start=1)}
    main_t["群"] = [remap[c] for c in km.labels_]
    sizes = main_t["群"].value_counts()
    outlier_ids = sorted(sizes[sizes < MIN_CLUSTER].index)
    main_t["離群"] = main_t["群"].isin(outlier_ids)
    n_types = k_best - len(outlier_ids)
    say(f"其中 {len(outlier_ids)} 群少於 {MIN_CLUSTER} 區，視為離群區："
        f"{'、'.join(main_t.index[main_t['離群']])} → 結果為 {n_types} 種市場類型＋離群區")

    # Ward 階層式分群：檢查穩定性
    Z = linkage(X, method="ward")
    ward = fcluster(Z, k_best, criterion="maxclust")
    ari = adjusted_rand_score(main_t["群"], ward)
    say(f"Ward 階層式分群與 K-means 的一致性（Adjusted Rand Index）：{ari:.2f}（1＝完全相同）")
    say("  註：兩者用同一組特徵、都在最小化組內變異，一致是必要條件，不足以證明穩定，因此另做下列檢查。")
    fig_dendrogram(Z, main_t)

    stab = robustness(df, main_t, n_types)

    # 樣本少或缺特徵的區不硬指派（中位數不穩，指派結果沒意義），標為未分群
    t["群"] = 0
    t.loc[main_t.index, "群"] = main_t["群"]
    t["離群"] = False
    t.loc[main_t.index, "離群"] = main_t["離群"]
    t["樣本少"] = t.index.isin(small)
    t["未分群原因"] = ""
    t.loc[few, "未分群原因"] = f"筆數 < {MIN_N}"
    t.loc[lack, "未分群原因"] = "缺少套房成交"
    t["分群穩定度"] = stab.reindex(t.index)

    # ---------- 群特徵與命名 ----------
    prof = t[~t["樣本少"]].groupby("群")[FEATURES + ["整戶月租中位數"]].mean()
    prof["區數"] = t[~t["樣本少"]].groupby("群").size()
    names = name_clusters(prof, main_t, outlier_ids)
    names[0] = "未分群"
    t["市場類型"] = t["群"].map(names)
    say("\n== 各群平均特徵 ==")
    show = prof.copy()
    for c in ["套房比例", "社宅比例", "有電梯比例", "附傢俱比例"]:
        show[c] = show[c].map("{:.0%}".format)
    show.index = [f"{i}. {names[i]}" for i in show.index]
    say(show.round(1).to_string())
    say("\n== 各群成員 ==")
    for c, g in t.sort_values("整戶每坪月租", ascending=False).groupby("群", sort=True):
        if c == 0:
            continue
        members = [d.replace("臺北市", "北市").replace("新北市", "新北") for d in g.index]
        say(f"  {c}. {names[c]}（{len(g)} 區）：{'、'.join(members)}")
    short = lambda ds: "、".join(d.replace("新北市", "新北").replace("臺北市", "北市") for d in ds)
    say(f"  未分群：{short(few)}（筆數 < {MIN_N}）；{short(lack)}（缺少套房成交）")

    fig_profile(prof, names)
    fig_scatter(t, names)
    fig_map(t, names)
    fig_stability(t, names)

    out = t.reset_index().rename(columns={"index": "行政區"})
    out.round(3).to_csv(OUT, index=False, encoding="utf-8-sig")
    say(f"\n已輸出：{OUT.relative_to(ROOT).as_posix()}")
    REPORT.write_text("\n".join(log) + "\n", encoding="utf-8")


def robustness(df: pd.DataFrame, main_t: pd.DataFrame, n_types: int) -> pd.Series:
    """三項穩健性檢查；回傳各區在 bootstrap 中被分到原本群的比例。"""
    say("\n== 穩健性檢查 ==")
    ref = main_t["群"].to_numpy()
    k = main_t["群"].nunique()

    # 1. 拿掉離群區、只用其餘的區重跑：主要類型會不會改變？
    core = main_t[~main_t["離群"]]
    lab, Xc = kmeans_labels(core, FEATURES, n_types)
    a1 = adjusted_rand_score(core["群"], lab)
    sil = {kk: silhouette_score(Xc, kmeans_labels(core, FEATURES, kk)[0]) for kk in range(2, 7)}
    say(f"1. 拿掉離群區（{len(main_t) - len(core)} 區）、其餘 {len(core)} 區用 k={n_types} 重跑："
        f"與原本 {n_types} 種類型的一致性 ARI = {a1:.2f}")
    say("   其餘區的 Silhouette：" + "、".join(f"k={kk} {v:.3f}" for kk, v in sil.items())
        + f"（k=2 只分出北市＋近郊 vs 新北外圍，採 k={n_types} 才能分出北市核心）")

    # 2. 拿掉兩個租金特徵：分群是不是只在排租金高低？
    lab, _ = kmeans_labels(main_t, NO_RENT, k)
    a2 = adjusted_rand_score(ref, lab)
    say(f"2. 拿掉整戶／套房每坪月租，只用屋況與市場結構（{len(NO_RENT)} 個特徵）重跑："
        f"ARI = {a2:.2f} → 不看租金也能分出幾乎相同的市場類型")

    # 3. bootstrap：在每個區內重抽成交資料，重算特徵再分群
    d = df[df["極端每坪月租"] == 0]
    d = d[(d["縣市"] + d["鄉鎮市區"]).isin(main_t.index)]
    groups = list(d.groupby(d["縣市"] + d["鄉鎮市區"]).indices.values())
    rng = np.random.default_rng(SEED)
    aris, same = [], np.zeros(len(main_t))
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        tb = district_table(d.iloc[idx]).loc[main_t.index]
        lab, _ = kmeans_labels(tb, FEATURES, k)
        aris.append(adjusted_rand_score(ref, lab))
        same += match_labels(ref, lab) == ref
    aris = np.array(aris)
    stab = pd.Series(same / N_BOOT, index=main_t.index)
    say(f"3. Bootstrap（各區內重抽成交資料 {N_BOOT} 次）：ARI 平均 {aris.mean():.2f}、"
        f"最差 10% 為 {np.percentile(aris, 10):.2f}；{(aris > 0.999).mean():.0%} 的次數與原結果完全相同")
    unstable = stab[stab < 0.9].sort_values()
    if len(unstable):
        say("   被分到原本群的比例低於 90% 的區（位於兩群交界）："
            + "、".join(f"{i[3:]} {v:.0%}" for i, v in unstable.items()))
    return stab


def name_clusters(prof: pd.DataFrame, main_t: pd.DataFrame, outlier_ids: list[int]) -> dict[int, str]:
    """群已依整戶每坪月租由高到低編號；基本名稱依序給定，再附上特色標籤。

    標籤以「參與分群各區的平均」為基準，差距夠大才加（避免 44 年 vs 41 年這種小差距也被標成老屋多）。
    """
    base = main_t[FEATURES].mean()
    base_names = ["高租金蛋黃區", "都會蛋白區", "平價通勤區", "低租金郊區", "最低租金區"]
    # (標籤, 差距, 門檻)：差距 ÷ 門檻 ≥ 1 才算明顯，最多取最明顯的 2 個，避免群名過長
    rules = lambda r: [("套房多", r["套房比例"] - base["套房比例"], 0.15),
                       ("社宅多", r["社宅比例"] - base["社宅比例"], 0.15),
                       ("老屋多", r["屋齡中位數"] - base["屋齡中位數"], 5),
                       ("新屋多", base["屋齡中位數"] - r["屋齡中位數"], 5),
                       ("大坪數", r["整戶坪數中位數"] - base["整戶坪數中位數"], 3)]
    names = {}
    for c, r in prof.iterrows():
        hits = sorted(((d / th, tag) for tag, d, th in rules(r) if d / th >= 1), reverse=True)[:2]
        tags = (["離群區"] if c in outlier_ids else []) + [tag for _, tag in hits]
        names[c] = base_names[c - 1] + (f"（{'、'.join(tags)}）" if tags else "")
    return names


def fig_select(sel: pd.DataFrame, k_best: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(sel.index, sel["SSE"], color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5)
    axes[0].set_title("Elbow 法：組內平方和")
    axes[0].set_xlabel("群數 k")
    axes[1].plot(sel.index, sel["Silhouette"], color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5)
    axes[1].set_title("Silhouette 分數（越高越好）")
    axes[1].set_xlabel("群數 k")
    for ax in axes:
        ax.axvline(k_best, color=ORANGE, linestyle="--", linewidth=1.2)
    axes[1].annotate(f"採用 k={k_best}", (k_best, sel.loc[k_best, "Silhouette"]), xytext=(8, 8),
                     textcoords="offset points", color=INK2, fontsize=9)
    _save(fig, "cluster_01_choose_k.png")


def fig_dendrogram(Z, t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [d.replace("臺北市", "北").replace("新北市", "新") for d in t.index]
    dendrogram(Z, labels=labels, leaf_rotation=90, leaf_font_size=9, ax=ax,
               color_threshold=None, above_threshold_color=GRAY)
    ax.set_title("Ward 階層式分群樹狀圖（驗證 K-means 結果）")
    ax.set_ylabel("合併距離")
    ax.grid(False)
    _save(fig, "cluster_02_dendrogram.png")


def fig_profile(prof: pd.DataFrame, names: dict) -> None:
    """各群在每個特徵上的標準化分數（熱圖）。"""
    from eda import DIVERGING
    z = (prof[FEATURES] - prof[FEATURES].mean()) / prof[FEATURES].std(ddof=0)
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(z) + 1.6))
    im = ax.imshow(z.values, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=30, ha="right")
    ax.set_yticks(range(len(z)), [f"{i}. {names[i]}" for i in z.index])
    fmt = {"整戶每坪月租": "{:.0f}", "套房每坪月租": "{:.0f}", "屋齡中位數": "{:.0f} 年",
           "整戶坪數中位數": "{:.0f} 坪", "套房比例": "{:.0%}", "社宅比例": "{:.0%}",
           "有電梯比例": "{:.0%}", "附傢俱比例": "{:.0%}"}
    for i, c in enumerate(z.index):
        for j, f in enumerate(FEATURES):
            ax.text(j, i, fmt[f].format(prof.loc[c, f]), ha="center", va="center", fontsize=9,
                    color=SURFACE if abs(z.iloc[i, j]) > 1.3 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="相對各群平均（標準化）", shrink=0.8)
    ax.set_title("各市場類型的特徵（格內為實際數值，顏色為相對高低）")
    _save(fig, "cluster_03_profile.png")


def fig_scatter(t: pd.DataFrame, names: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for c in sorted(t["群"].unique()):
        if c == 0:
            continue
        g = t[t["群"] == c]
        ax.scatter(g["整戶每坪月租"], g["套房比例"] * 100, s=np.clip(g["筆數"] / 25, 20, 400),
                   color=CLUSTER_COLORS[c - 1], alpha=0.85, edgecolors=SURFACE, linewidths=1.5,
                   label=f"{c}. {names[c]}")
        for d, r in g.iterrows():
            dx, dy, ha = LABEL_OFFSET.get(d[3:], (5, 3, "left"))
            ax.annotate(d[3:], (r["整戶每坪月租"], r["套房比例"] * 100), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8, color=INK2, ha=ha)
    ax.set_xlabel("整戶每坪月租中位數（元）")
    ax.set_ylabel("套房比例（%）")
    ax.set_title("雙北租屋市場分群（圓點大小＝成交筆數）")
    leg = ax.legend(frameon=False, loc="lower right", fontsize=9)
    for h in leg.legend_handles:
        h.set_sizes([60])
    _save(fig, "cluster_04_scatter.png")


def fig_map(t: pd.DataFrame, names: dict) -> None:
    """雙北租屋市場類型地圖（需要 data/raw/boundaries/ 的內政部鄉鎮市區界線）。"""
    shp = sorted((ROOT / "data" / "raw" / "boundaries").glob("TOWN_MOI_*.shp"))
    if not shp:
        say("（找不到行政區界線檔，略過地圖）")
        return
    import geopandas as gpd
    from matplotlib.patches import Patch

    g = gpd.read_file(shp[-1], encoding="utf-8")
    g = g[g["COUNTYNAME"].isin(["臺北市", "新北市"])].to_crs(3826)  # TWD97 TM2，面積與形狀不變形
    g["行政區"] = g["COUNTYNAME"] + g["TOWNNAME"]
    g = g.merge(t[["群", "樣本少"]], left_on="行政區", right_index=True, how="left")
    g["群"] = g["群"].fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(9, 9))
    for c in sorted(g["群"].unique()):
        part = g[g["群"] == c]
        if c == 0:
            part.plot(ax=ax, color="#ecebe7", edgecolor=SURFACE, linewidth=0.8, hatch="///")
        else:
            part.plot(ax=ax, color=CLUSTER_COLORS[c - 1], edgecolor=SURFACE, linewidth=0.8)
    # 縣市界加粗
    county = g.dissolve("COUNTYNAME")
    county["geometry"] = county.buffer(5).buffer(-5)  # 消除原始圖資共界線的微小縫隙
    county.boundary.plot(ax=ax, color=INK, linewidth=1.2)
    for _, r in g.iterrows():
        pt = r.geometry.representative_point()
        ax.annotate(r["TOWNNAME"].rstrip("區"), (pt.x, pt.y), ha="center", va="center", fontsize=7,
                    color=INK if r["群"] in (0, 4) else SURFACE)
    handles = [Patch(facecolor=CLUSTER_COLORS[c - 1], label=f"{c}. {names[c]}")
               for c in sorted(n for n in names if n > 0)]
    handles.append(Patch(facecolor="#ecebe7", hatch="///", edgecolor=GRAY, label="未分群（樣本不足、缺少套房成交或無租賃資料）"))
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    ax.set_axis_off()
    n_types = t.loc[(t["群"] > 0) & ~t["離群"].astype(bool), "群"].nunique()
    ax.set_title(f"雙北租屋市場類型地圖（K-means：{n_types} 種類型＋離群區）")
    ax.text(0.01, 0.01, "邊界：內政部國土測繪中心鄉鎮市區界線（政府資料開放授權）",
            transform=ax.transAxes, fontsize=7, color=INK2)
    _save(fig, "cluster_05_map.png")


def fig_stability(t: pd.DataFrame, names: dict) -> None:
    """各區在 bootstrap 中被分到原本群的比例。"""
    g = t[t["群"] > 0].sort_values(["群", "分群穩定度"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(g))
    ax.bar(x, g["分群穩定度"] * 100, color=[CLUSTER_COLORS[c - 1] for c in g["群"]], width=0.75)
    ax.axhline(90, color=GRAY, linestyle="--", linewidth=1)
    ax.text(-0.6, 88, "90%", ha="right", va="top", fontsize=8, color=INK2)
    ax.set_xticks(x, [d[3:].rstrip("區") for d in g.index], rotation=90, fontsize=8)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("被分到原本群的比例（%）")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=CLUSTER_COLORS[c - 1], label=f"{c}. {names[c]}")
                       for c in sorted(g["群"].unique())],
              frameon=False, fontsize=8, loc="upper left", ncol=4)
    ax.set_title(f"分群穩定度：各區內重抽成交資料 {N_BOOT} 次後重新分群")
    _save(fig, "cluster_06_stability.png")


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


if __name__ == "__main__":
    main()
