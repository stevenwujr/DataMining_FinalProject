"""租屋次市場：控制物件條件後的區位溢價 ＋ 空間相連分群（研究問題 4 延伸）

行政區分群（src/cluster.py）用的是各區「實際成交」的平均特徵，會混到物件組成
（某區每坪租金高，可能只是套房多）。這支程式改問：「同樣的房子，放在哪裡會比較貴？」

1. 區位溢價：用 app 使用的模型（models/xgb_rent_model_life.joblib）對每筆成交算 SHAP，
   把「行政區＋交通／醫療／學區＋生活機能」這些位置特徵的貢獻加總，
   得到這筆物件因為地段而比平均物件貴或便宜多少（%）。坪數、屋齡、社宅等物件條件已被分離出去。
2. 彙整到網格：雙北切成 1 km 格子（另以 500 m、2 km 對照），每格取區位溢價中位數，
   只保留成交 ≥ 30 筆的格子；地址回退到行政區中心的案件座標不準，不納入。
3. 空間相連分群：Ward 階層式分群加上「相鄰格子才能合併」的限制，劃出租屋次市場；
   與主體不相連、少於 5 格的零星區塊（偏遠海邊聚落）不硬併，另外標示。
4. 和行政區比較：次市場與行政區各能解釋多少區位溢價的差異、哪些行政區被切成好幾個次市場。

用法（在專案根目錄）：
    python src/cluster_submarket.py

前置：src/train_model_life.py 產生的模型、src/life_features.py 產生的 rentals_life_features.csv。
地圖需要 data/raw/boundaries/ 的內政部鄉鎮市區界線（python src/download_data.py）。

輸出：
    data/processed/submarket_cells.csv
    reports/cluster_submarket_results.txt
    reports/figures/submarket_*.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from xgboost import DMatrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eda import DIVERGING, GRAY, INK, INK2, SURFACE  # noqa: E402  共用字型與配色
from life_features import FEAT_OUT, LIFE_COLS  # noqa: E402
from train_model_b import CAT_COLS, MIN_DISTRICT_N, POI_NUM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "xgb_rent_model_life.joblib"
CELLS_OUT = PROC / "submarket_cells.csv"
REPORT = ROOT / "reports" / "cluster_submarket_results.txt"
FIG = ROOT / "reports" / "figures"

CELL_M = 1000                 # 主分析格子大小（公尺）
SENSITIVITY_M = [500, 1000, 2000]
MIN_N = 30                    # 每格最少成交筆數
GAP = 2                       # 相鄰：兩格之間最多隔 1 個空格（5×5 範圍）也算相連，避免成交少的空格切斷市場
MIN_COMP = 5                  # 少於 5 格、又不和主體相連的零星區塊不併入次市場
K_RANGE = range(3, 16)
BASEMAP = "#d8d6d0"            # 底圖（成交不足的區域）比色階中點深，0% 附近的格子才看得出來
LOCATION_PREFIX = "行政區_"     # 行政區 one-hot 欄位
LOCATION_NUM = set(POI_NUM) | set(LIFE_COLS)

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


# ---------------------------------------------------------------- 1. 區位溢價
def load_data() -> pd.DataFrame:
    """與 train_model_life.py 相同的前處理，只保留模型可用的案件。"""
    df = pd.read_csv(PROC / "rentals_features.csv", encoding="utf-8-sig", parse_dates=["租賃日期"])
    life = pd.read_csv(FEAT_OUT, encoding="utf-8-sig")
    df = df.merge(life, on="編號", how="left", validate="one_to_one")
    df["原行政區"] = df["縣市"] + df["鄉鎮市區"]
    df["行政區"] = df["原行政區"]
    counts = df["行政區"].value_counts()
    small = counts[counts < MIN_DISTRICT_N].index
    df.loc[df["行政區"].isin(small), "行政區"] = df["縣市"] + "其他偏遠區"
    df["月份序"] = (df["租賃日期"].dt.year - 2023) * 12 + df["租賃日期"].dt.month - 7
    return df[df["極端每坪月租"] == 0].reset_index(drop=True)


def is_location(col: str) -> bool:
    col = col.replace("missingindicator_", "")
    return col.startswith(LOCATION_PREFIX) or col in LOCATION_NUM


def location_premium(df: pd.DataFrame) -> pd.DataFrame:
    """每筆成交的 SHAP（log 尺度），拆成「區位」與「物件條件」兩部分。"""
    bundle = joblib.load(MODEL)
    pipe = bundle["pipeline"]
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    cols = bundle["cat_cols"] + bundle["num_cols"]
    Xt = prep.transform(df[cols])
    names = prep.get_feature_names_out()
    # XGBoost 內建 TreeSHAP（與 shap.TreeExplainer 相同演算法，多執行緒、快很多）
    contrib = model.get_booster().predict(DMatrix(Xt, feature_names=list(names)), pred_contribs=True)
    loc_mask = np.array([is_location(c) for c in names])
    dist_mask = np.array([c.startswith(LOCATION_PREFIX) for c in names])
    sv = contrib[:, :-1]
    out = pd.DataFrame({
        "區位_log": sv[:, loc_mask].sum(axis=1),
        "行政區_log": sv[:, dist_mask].sum(axis=1),
        "物件_log": sv[:, ~loc_mask].sum(axis=1),
    })
    say(f"模型：{bundle['model_name']}（{len(names)} 個輸入欄位，其中 {loc_mask.sum()} 個屬於區位："
        f"行政區、交通／醫療／學區 {len(POI_NUM)} 項、生活機能 {len(LIFE_COLS)} 項）")
    return out


# ---------------------------------------------------------------- 2. 網格
def make_cells(df: pd.DataFrame, size: int) -> tuple[pd.DataFrame, pd.Series]:
    """回傳（格子表, 每筆案件所在格子 id）。格子表只含成交 ≥ MIN_N 的格子。"""
    gx = np.floor(df["x_3826"] / size).astype(int)
    gy = np.floor(df["y_3826"] / size).astype(int)
    cid = gx.astype(str) + "_" + gy.astype(str)
    g = df.assign(cid=cid, gx=gx, gy=gy).groupby("cid")
    cells = pd.DataFrame({
        "gx": g["gx"].first(), "gy": g["gy"].first(), "筆數": g.size(),
        "區位溢價": np.expm1(g["區位_log"].median()) * 100,
        "物件條件": np.expm1(g["物件_log"].median()) * 100,
        "每坪月租": g["每坪月租"].median(),
        "套房比例": g["出租型態"].agg(lambda s: s.isin(["獨立套房", "分租套房", "分租雅房"]).mean()),
        "屋齡": g["屋齡"].median(),
        "捷運距離": g["mrt_walk_dist_m"].median(),
        "行政區": g["原行政區"].agg(lambda s: s.mode().iat[0]),
    })
    cells = cells[cells["筆數"] >= MIN_N].copy()
    cells["x"] = (cells["gx"] + 0.5) * size
    cells["y"] = (cells["gy"] + 0.5) * size
    return cells, cid


def adjacency(cells: pd.DataFrame) -> tuple[list[int], list[int]]:
    """兩格的格座標相差 ≤ GAP 就視為相鄰（中間可隔 1 個成交不足的空格）。"""
    pos = {(a, b): i for i, (a, b) in enumerate(zip(cells["gx"], cells["gy"]))}
    rows, cols = [], []
    for (a, b), i in pos.items():
        for da in range(-GAP, GAP + 1):
            for db in range(-GAP, GAP + 1):
                j = pos.get((a + da, b + db))
                if j is not None and j != i:
                    rows.append(i)
                    cols.append(j)
    return rows, cols


def island_mask(cells: pd.DataFrame) -> np.ndarray:
    """不和其他格子相連、且少於 MIN_COMP 格的零星區塊 → True。"""
    rows, cols = adjacency(cells)
    n = len(cells)
    _, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)),
                                  directed=False)
    sizes = np.bincount(lab)
    return sizes[lab] < MIN_COMP


def connectivity(cells: pd.DataFrame) -> coo_matrix:
    """相鄰矩陣；剩下不相連的較大區塊（例如林口）以最近的一條邊接回主體，避免分群提早停止。"""
    rows, cols = adjacency(cells)
    n = len(cells)
    xy = cells[["gx", "gy"]].to_numpy(float)
    while True:
        A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        n_comp, lab = connected_components(A, directed=False)
        if n_comp == 1:
            return A
        main = np.bincount(lab).argmax()
        tree = cKDTree(xy[lab == main])
        main_idx = np.where(lab == main)[0]
        for c in set(range(n_comp)) - {main}:
            idx = np.where(lab == c)[0]
            d, j = tree.query(xy[idx])
            i = idx[d.argmin()]
            k = main_idx[j[d.argmin()]]
            rows += [i, k]
            cols += [k, i]


def submarkets(cells: pd.DataFrame, k: int) -> np.ndarray:
    """回傳每格的次市場編號（1 = 區位溢價最高）；零星區塊為 0。"""
    lab = np.zeros(len(cells), dtype=int)
    core = ~island_mask(cells)
    lab[core] = regionalize(cells[core], k, connectivity(cells[core]))
    return lab


def regionalize(cells: pd.DataFrame, k: int, A) -> np.ndarray:
    X = cells[["區位溢價"]].to_numpy()
    lab = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=A).fit_predict(X)
    # 依區位溢價由高到低重新編號：次市場 1 最貴
    order = pd.Series(X[:, 0]).groupby(lab).mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order, start=1)}
    return np.array([remap[x] for x in lab])


def explained(values: np.ndarray, groups, weights: np.ndarray | None = None) -> float:
    """組間變異占總變異的比例（η²）：分組能解釋多少差異。"""
    w = np.ones(len(values)) if weights is None else weights
    s = pd.DataFrame({"v": values, "g": np.asarray(groups), "w": w})
    mu = np.average(s["v"], weights=s["w"])
    gm = s.groupby("g").apply(lambda d: np.average(d["v"], weights=d["w"]), include_groups=False)
    gw = s.groupby("g")["w"].sum()
    between = (gw * (gm - mu) ** 2).sum()
    total = (s["w"] * (s["v"] - mu) ** 2).sum()
    return float(between / total)


# ---------------------------------------------------------------- 主程式
def main() -> None:
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_data()
    prem = location_premium(df)
    df = pd.concat([df, prem], axis=1)
    say(f"可用案件 {len(df):,} 筆（排除極端每坪月租）")
    say("區位溢價＝行政區＋交通／醫療／學區＋生活機能的 SHAP 合計（log 尺度換成 %）："
        f"全部案件中位數 {np.expm1(df['區位_log'].median()):+.1%}，"
        f"P10 {np.expm1(df['區位_log'].quantile(0.1)):+.1%}、P90 {np.expm1(df['區位_log'].quantile(0.9)):+.1%}")
    say("  註：SHAP 以全部資料訓練的模型計算，屬描述性拆解，不是樣本外預測。")
    micro = df["區位_log"] - df["行政區_log"]
    say(f"區位溢價的組成（log 尺度標準差）：行政區本身 {df['行政區_log'].std():.3f}、"
        f"微區位（交通／醫療／學區＋生活機能）{micro.std():.3f}")

    geo_ok = df["geocode_level"] != "district_centroid"
    say(f"網格分析排除地址回退到行政區中心的案件 {(~geo_ok).sum():,} 筆（座標不是實際位置）")
    d = df[geo_ok].reset_index(drop=True)

    # ---------- 主分析：1 km ----------
    cells, cid = make_cells(d, CELL_M)
    covered = cid.isin(cells.index)
    say(f"\n== {CELL_M} m 網格 ==")
    say(f"成交 ≥ {MIN_N} 筆的格子 {len(cells)} 個，涵蓋 {covered.sum():,} 筆（{covered.mean():.1%}）")
    r = np.corrcoef(cells["區位溢價"], np.log(cells["每坪月租"]))[0, 1]
    r2 = np.corrcoef(cells["物件條件"], np.log(cells["每坪月租"]))[0, 1]
    say(f"格子的區位溢價與每坪月租（log）相關 r = {r:.2f}；物件條件部分 r = {r2:.2f}")

    isl = island_mask(cells)
    isl_d = cells[isl].groupby("行政區").agg(格數=("筆數", "size"), 筆數=("筆數", "sum"),
                                         溢價=("區位溢價", "mean"))
    say(f"零星區塊（不和其他格子相連、少於 {MIN_COMP} 格）{isl.sum()} 格、{int(cells.loc[isl, '筆數'].sum()):,} 筆，"
        "不併入次市場：" + "、".join(f"{dd[3:]} {int(r['格數'])} 格（溢價 {r['溢價']:+.0f}%）"
                                for dd, r in isl_d.iterrows()))
    core = cells[~isl].copy()
    A = connectivity(core)
    w = core["筆數"].to_numpy(float)
    eta_d = explained(core["區位溢價"].to_numpy(), core["行政區"], w)
    n_dist = core["行政區"].nunique()
    spread = cells.groupby("行政區").apply(
        lambda g: g["區位溢價"].max() - g["區位溢價"].min() if len(g) >= 3 else np.nan,
        include_groups=False).dropna().sort_values(ascending=False)
    say(f"同一行政區內格子之間的區位溢價差距（最高格－最低格，有 3 格以上的 {len(spread)} 區）："
        f"中位數 {spread.median():.0f} 個百分點；差距最大："
        + "、".join(f"{d[3:]} {v:.0f}" for d, v in spread.head(5).items()))
    types = pd.read_csv(PROC / "district_clusters.csv", encoding="utf-8-sig").set_index("行政區")["群"]
    cells["行政區分群"] = cells["行政區"].map(types).fillna(0).astype(int)
    core["行政區分群"] = cells.loc[core.index, "行政區分群"]
    eta_t = explained(core["區位溢價"].to_numpy(), core["行政區分群"], w)

    say("\n== 選擇次市場數 k（空間相連 Ward 分群） ==")
    rows = []
    for k in K_RANGE:
        lab = regionalize(core, k, A)
        rows.append({"k": k, "解釋比例 η²": explained(core["區位溢價"].to_numpy(), lab, w),
                     "最小群格數": int(np.bincount(lab)[1:].min())})
    sel = pd.DataFrame(rows).set_index("k")
    say(sel.round(3).to_string())
    n_types = core.loc[core["行政區分群"] > 0, "行政區分群"].nunique()
    say(f"對照：src/cluster.py 的行政區分群（{n_types} 群）η² = {eta_t:.3f}；"
        f"直接用 {n_dist} 個行政區分組 η² = {eta_d:.3f}")
    say("  註：區位溢價本身包含「行政區」特徵的貢獻，所以用行政區分組的解釋力天生偏高。")
    # k 的選擇：η² 到 k=6 為 0.93，之後每多一群只增加不到 1 個百分點（Elbow 轉折點）；
    # k=6 已超過直接用 30 個行政區分組的解釋力，最小的群仍有 18 格；k≥9 開始出現只有 2 格的小群。
    # 6 群由內而外：北市核心 → 內環 → 外環 → 汐止 → 新北西南外圍 → 淡水八里，都能清楚命名，因此採用 k=6。
    k_best = 6
    beat = sel.index[sel["解釋比例 η²"] >= eta_d]
    say(f"採用 k = {k_best}：Elbow 轉折點（之後每多一群 η² 增加不到 1 個百分點）；"
        f"{beat.min()} 個次市場就能達到 {n_dist} 個行政區的解釋力")
    say(f"同樣群數的公平比較：次市場 {n_types} 群 η² = {sel.loc[n_types, '解釋比例 η²']:.3f} vs "
        f"行政區分群 {n_types} 群 η² = {eta_t:.3f}")
    fig_choose_k(sel, k_best, [(f"行政區分群（{n_types} 群）", eta_t), (f"{n_dist} 個行政區", eta_d)])

    cells["次市場"] = 0
    cells.loc[core.index, "次市場"] = regionalize(core, k_best, A)
    core["次市場"] = cells.loc[core.index, "次市場"]
    eta_s = explained(core["區位溢價"].to_numpy(), core["次市場"], w)

    # ---------- 次市場特徵 ----------
    say(f"\n== {k_best} 個租屋次市場（依區位溢價由高到低） ==")
    prof = summarize(core)
    say(prof.to_string())
    fig_profile(prof)

    # ---------- 與行政區比較 ----------
    say("\n== 次市場 vs 行政區 ==")
    say(f"區位溢價差異的解釋比例（η²，依成交筆數加權）：行政區分群 {n_types} 群 {eta_t:.1%}；"
        f"{n_dist} 個行政區 {eta_d:.1%}；空間相連次市場 {k_best} 群 {eta_s:.1%}")
    m = core["行政區分群"] > 0
    say(f"兩種劃分的一致性（格子層級 ARI）："
        f"{adjusted_rand_score(core.loc[m, '行政區分群'], core.loc[m, '次市場']):.2f}")
    split = core.groupby("行政區").apply(
        lambda g: g.groupby("次市場")["筆數"].sum() / g["筆數"].sum(), include_groups=False)
    split = split[split >= 0.10]   # 至少占該區成交 10% 才算「有涵蓋」
    n_sub = split.groupby(level=0).size()
    multi = n_sub[n_sub >= 2].sort_values(ascending=False)
    say(f"有 {len(multi)} / {len(n_sub)} 個行政區橫跨 2 個以上次市場（各占該區成交 ≥ 10%）：")
    for dist, n in multi.items():
        parts = "、".join(f"次市場 {s}（{v:.0%}）" for s, v in split[dist].sort_values(ascending=False).items())
        say(f"  {dist}：{n} 個 → {parts}")
    say("各次市場涵蓋的行政區（占該次市場成交 ≥ 10%）：")
    for s, g in core.groupby("次市場"):
        share = g.groupby("行政區")["筆數"].sum() / g["筆數"].sum()
        share = share[share >= 0.10].sort_values(ascending=False)
        say(f"  次市場 {s}：" + "、".join(f"{dd[3:]}（{v:.0%}）" for dd, v in share.items()))

    # ---------- 格子大小敏感度 ----------
    say("\n== 格子大小敏感度（同樣流程換格子大小） ==")
    labels_by_size, prem_by_size = {}, {}
    for size in SENSITIVITY_M:
        c2, cid2 = make_cells(d, size)
        c2["次市場"] = submarkets(c2, k_best)
        labels_by_size[size] = cid2.map(c2.loc[c2["次市場"] > 0, "次市場"])
        prem_by_size[size] = cid2.map(c2["區位溢價"])
        cc = c2[c2["次市場"] > 0]
        w2 = cc["筆數"].to_numpy(float)
        types2 = cc["行政區"].map(types).fillna(0)
        say(f"  {size:>5} m：格子 {len(c2):>4} 個（零星 {(c2['次市場'] == 0).sum()}）、"
            f"涵蓋 {cid2.isin(c2.index).mean():.1%}；η² 次市場 "
            f"{explained(cc['區位溢價'].to_numpy(), cc['次市場'], w2):.1%} vs 行政區分群 "
            f"{explained(cc['區位溢價'].to_numpy(), types2, w2):.1%}")
    base = labels_by_size[CELL_M]
    for size in SENSITIVITY_M:
        if size == CELL_M:
            continue
        both = base.notna() & labels_by_size[size].notna()
        r_p = np.corrcoef(prem_by_size[CELL_M][both], prem_by_size[size][both])[0, 1]
        top = both & (base == 1)
        keep = (labels_by_size[size][top] == 1).mean()
        say(f"  {size} m vs {CELL_M} m（兩者都有涵蓋的 {both.sum():,} 筆案件）：區位溢價相關 r = {r_p:.2f}；"
            f"次市場劃分一致性 ARI = {adjusted_rand_score(base[both], labels_by_size[size][both]):.2f}；"
            f"{CELL_M} m 的北市核心（次市場 1）有 {keep:.0%} 在 {size} m 也屬最高溢價群")
    say("  → 區位溢價地圖本身幾乎不受格子大小影響；次市場界線則會隨格子大小移動，應視為近似劃分。")

    fig_premium_map(cells)
    fig_submarket_map(cells, prof)

    out = cells.reset_index().rename(columns={"cid": "格子"})
    out.round(2).to_csv(CELLS_OUT, index=False, encoding="utf-8-sig")
    say(f"\n已輸出：{CELLS_OUT.relative_to(ROOT).as_posix()}")
    say(f"總耗時 {time.time() - t0:.0f}s")
    REPORT.write_text("\n".join(log) + "\n", encoding="utf-8")


def summarize(cells: pd.DataFrame) -> pd.DataFrame:
    g = cells.groupby("次市場")
    w = cells["筆數"]
    wavg = lambda col: g.apply(lambda x: np.average(x[col], weights=x["筆數"]), include_groups=False)
    prof = pd.DataFrame({
        "格數": g.size(),
        "成交筆數": g["筆數"].sum(),
        "區位溢價%": wavg("區位溢價").round(1),
        "每坪月租": wavg("每坪月租").round(0),
        "套房比例": wavg("套房比例").map("{:.0%}".format),
        "屋齡": wavg("屋齡").round(0),
        "捷運距離m": wavg("捷運距離").round(0),
        "主要行政區": g.apply(lambda x: "、".join(
            (x.groupby("行政區")["筆數"].sum().sort_values(ascending=False).index[:3]).str[3:]),
            include_groups=False),
    })
    del w
    return prof


# ---------------------------------------------------------------- 圖
def _boundaries():
    shp = sorted((ROOT / "data" / "raw" / "boundaries").glob("TOWN_MOI_*.shp"))
    if not shp:
        return None
    import geopandas as gpd
    g = gpd.read_file(shp[-1], encoding="utf-8")
    return g[g["COUNTYNAME"].isin(["臺北市", "新北市"])].to_crs(3826)


def _cell_polys(cells: pd.DataFrame, size: int):
    import geopandas as gpd
    from shapely.geometry import box
    geom = [box(gx * size, gy * size, (gx + 1) * size, (gy + 1) * size)
            for gx, gy in zip(cells["gx"], cells["gy"])]
    return gpd.GeoDataFrame(cells.copy(), geometry=geom, crs=3826)


def _map_frame(ax, bnd, cells):
    if bnd is not None:
        bnd.plot(ax=ax, color=BASEMAP, edgecolor=SURFACE, linewidth=0.6, zorder=0)
    xmin, xmax = cells["x"].min() - 4000, cells["x"].max() + 4000
    ymin, ymax = cells["y"].min() - 4000, cells["y"].max() + 4000
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_axis_off()


def _district_lines(ax, bnd):
    if bnd is not None:
        bnd.boundary.plot(ax=ax, color=INK, linewidth=0.5, alpha=0.55, zorder=3)
        county = bnd.dissolve("COUNTYNAME")
        county["geometry"] = county.buffer(5).buffer(-5)
        county.boundary.plot(ax=ax, color=INK, linewidth=1.2, zorder=4)


def fig_choose_k(sel: pd.DataFrame, k_best: int, refs: list[tuple[str, float]]) -> None:
    from eda import BLUE, ORANGE
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(sel.index, sel["解釋比例 η²"] * 100, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5,
            label="空間相連次市場")
    for (name, v), ls in zip(refs, ["--", ":"]):
        ax.axhline(v * 100, color=GRAY, linestyle=ls, linewidth=1.2)
        ax.text(sel.index.min(), v * 100 + 0.6, f"對照：{name} {v:.0%}", ha="left", va="bottom",
                fontsize=8.5, color=INK2)
    ax.axvline(k_best, color=ORANGE, linestyle="--", linewidth=1.2)
    ax.annotate(f"採用 k={k_best}", (k_best, sel.loc[k_best, "解釋比例 η²"] * 100), xytext=(-8, 8), ha="right",
                textcoords="offset points", color=INK2, fontsize=9)
    ax.set_ylim(min(v for _, v in refs) * 100 - 4, 100)
    ax.set_xlabel("次市場數 k")
    ax.set_ylabel("可解釋的區位溢價差異（%）")
    ax.set_title("次市場數與解釋力（空間相連 Ward 分群）")
    _save(fig, "submarket_01_choose_k.png")


def fig_premium_map(cells: pd.DataFrame) -> None:
    from matplotlib.colors import TwoSlopeNorm
    bnd = _boundaries()
    poly = _cell_polys(cells, CELL_M)
    fig, ax = plt.subplots(figsize=(9, 9))
    _map_frame(ax, bnd, cells)
    lim = np.ceil(np.abs(cells["區位溢價"]).quantile(0.98) / 10) * 10
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    poly.plot(ax=ax, column="區位溢價", cmap=DIVERGING, norm=norm, edgecolor=SURFACE, linewidth=0.3, zorder=2)
    _district_lines(ax, bnd)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=norm)
    cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.01)
    cb.set_label("區位溢價（%，同樣條件的房子比平均貴或便宜）")
    ax.set_title(f"控制物件條件後的區位溢價（{CELL_M // 1000} km 網格，成交 ≥ {MIN_N} 筆）")
    ax.text(0, -0.01, "藍＝同樣條件的房子在這裡比較貴，橘＝比較便宜；灰底＝成交不足的區域。"
            "邊界：內政部國土測繪中心鄉鎮市區界線（政府資料開放授權）", transform=ax.transAxes,
            va="top", fontsize=7, color=INK2)
    _save(fig, "submarket_02_premium_map.png")


def fig_submarket_map(cells: pd.DataFrame, prof: pd.DataFrame) -> None:
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch
    import geopandas as gpd
    bnd = _boundaries()
    poly = _cell_polys(cells, CELL_M)
    main, isl = poly[poly["次市場"] > 0].copy(), poly[poly["次市場"] == 0]
    main["次市場溢價"] = main["次市場"].map(prof["區位溢價%"])
    lim = np.ceil(np.abs(prof["區位溢價%"]).max() / 10) * 10
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    fig, ax = plt.subplots(figsize=(9, 9.6))
    _map_frame(ax, bnd, cells)
    main.plot(ax=ax, column="次市場溢價", cmap=DIVERGING, norm=norm, edgecolor=SURFACE, linewidth=0.3,
              zorder=2)
    if len(isl):
        isl.plot(ax=ax, color="#d9d8d3", edgecolor=GRAY, linewidth=0.4, hatch="////", zorder=2)
    # 次市場之間畫粗白線，讓相連的區塊一眼可辨
    zones = main.dissolve("次市場")
    gpd.GeoSeries(zones.geometry.boundary, crs=3826).plot(ax=ax, color=SURFACE, linewidth=2.2, zorder=3)
    _district_lines(ax, bnd)
    for s, g in main.groupby("次市場"):
        c = g.loc[g["筆數"].idxmax()]   # 標在該次市場成交最多的格子上
        ax.annotate(str(s), (c["x"], c["y"]), ha="center", va="center", fontsize=10, fontweight="bold",
                    color=INK, zorder=5, bbox=dict(boxstyle="circle,pad=0.25", fc=SURFACE, ec=INK, lw=0.8))
    handles = [Patch(facecolor=DIVERGING(norm(prof.loc[s, "區位溢價%"])),
                     label=f"{s}. {prof.loc[s, '主要行政區']}（區位溢價 {pct(prof.loc[s, '區位溢價%'])}）")
               for s in prof.index]
    if len(isl):
        handles.append(Patch(facecolor="#d9d8d3", edgecolor=GRAY, hatch="////", label="零星區塊（未併入次市場）"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=2, frameon=False,
               fontsize=8.5)
    ax.set_title(f"租屋次市場：空間相連分群（{len(prof)} 群）與行政區界線")
    fig.text(0.02, 0.01, "黑細線＝行政區界；白粗線＝次市場界；圓圈數字標在各次市場成交最多的格子。"
             "邊界：內政部國土測繪中心鄉鎮市區界線", fontsize=7, color=INK2)
    fig.subplots_adjust(bottom=0.12)
    _save(fig, "submarket_03_map.png")


def fig_profile(prof: pd.DataFrame) -> None:
    from matplotlib.colors import TwoSlopeNorm
    lim = np.ceil(np.abs(prof["區位溢價%"]).max() / 10) * 10
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(prof) + 1.4))
    y = np.arange(len(prof))[::-1]
    ax.barh(y, prof["區位溢價%"], color=[DIVERGING(norm(v)) for v in prof["區位溢價%"]], height=0.62)
    ax.axvline(0, color=INK2, linewidth=0.8)
    for yi, (s, r) in zip(y, prof.iterrows()):
        v = r["區位溢價%"]
        ax.text(v + (1 if v >= 0 else -1), yi, pct(v), va="center", ha="left" if v >= 0 else "right",
                fontsize=9, color=INK)
    ax.set_yticks(y, [f"{s}. {r['主要行政區']}（{r['成交筆數']:,} 筆）" for s, r in prof.iterrows()], fontsize=9)
    ax.set_xlim(-lim - 8, lim + 8)
    ax.set_xlabel("區位溢價（%，成交筆數加權平均）")
    ax.grid(axis="y", visible=False)
    ax.set_title("各租屋次市場的區位溢價")
    _save(fig, "submarket_04_profile.png")


def pct(v: float) -> str:
    """+31%、−10%；四捨五入後為 0 時寫 0%（避免出現 −0%）。"""
    v = round(float(v))
    return "0%" if v == 0 else f"{v:+d}%"


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


if __name__ == "__main__":
    main()
