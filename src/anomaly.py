"""異常偵測：找出明顯偏離行情的租賃案件（研究問題 3＋期中回饋）。

用法（在專案根目錄，先跑 preprocess → model）：
    python src/anomaly.py

兩種「行情」基準並用：
  A. 模型殘差：實際租金 vs XGBoost 依物件條件預測的租金（已控制坪數、屋齡、社宅等）。
     依出租型態算 robust z 分數（中位數／MAD），|z| ≥ 3 視為明顯偏離。
  B. 同地段行情（期中回饋建議）：同一路段、同出租型態的每坪月租中位數；
     路段樣本不足時退回同行政區。只看地段，不控制物件條件。
再用 Isolation Forest 綜合多個面向（殘差、地段偏離、坪數、屋齡、租期…）找「組合怪異」的案件。

輸出：
    data/processed/anomalies.csv        每筆的分數與標記
    reports/anomaly_results.txt         統計摘要
    reports/anomaly_review_sample.csv   偏貴／划算各抽 25 筆，供人工抽查
    reports/figures/anomaly_*.png
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from eda import BLUE, GRAY, INK2, ORANGE, SURFACE  # 共用字型與配色

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "rentals_clean.csv"
PRED = ROOT / "data" / "processed" / "predictions.csv"
OUT = ROOT / "data" / "processed" / "anomalies.csv"
REPORT = ROOT / "reports" / "anomaly_results.txt"
SAMPLE = ROOT / "reports" / "anomaly_review_sample.csv"
FIG = ROOT / "reports" / "figures"

Z_CUT = 3.0
PEER_MIN_N = 10
IF_CONTAMINATION = 0.02
SEED = 42

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


ROAD_RE = re.compile(r"([^\d０-９里鄰]+?(?:路|街|大道)(?:[一二三四五六七八九十]+段)?)")


def road_of(addr: str) -> str | float:
    """從門牌取出路段，例如『臺北市松山區寶清街１０１巷４１號』→『寶清街』。"""
    if not isinstance(addr, str) or "區" not in addr:
        return np.nan
    m = ROAD_RE.search(addr.split("區", 1)[1])
    return m.group(1) if m else np.nan


def robust_z(x: pd.Series, ref: pd.Series) -> float:
    med = ref.median()
    mad = (ref - med).abs().median() * 1.4826
    return (x - med) / mad


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(CLEAN, encoding="utf-8-sig", parse_dates=["租賃日期"])
    pred = pd.read_csv(PRED, encoding="utf-8-sig")[
        ["編號", "行政區", "預測月租", "合理下限", "合理上限", "殘差比", "預測來源"]]
    df = clean.merge(pred, on="編號", how="inner")
    say(f"分析筆數：{len(df):,}（含 {int(df['極端每坪月租'].sum()):,} 筆清理時標記的極端值）")

    # ---------- A. 模型殘差 ----------
    df["log殘差"] = np.log(df["月租金"] / df["預測月租"])
    ref_mask = df["預測來源"] != "極端值"  # 用正常案件估計各型態殘差的中心與尺度
    df["殘差z"] = np.nan
    for t, g in df.groupby("出租型態"):
        ref = g.loc[ref_mask.loc[g.index], "log殘差"]
        df.loc[g.index, "殘差z"] = robust_z(g["log殘差"], ref)
    df["三級判斷"] = np.select([df["月租金"] > df["合理上限"], df["月租金"] < df["合理下限"]],
                           ["偏貴", "划算"], "合理")
    df["明顯異常"] = np.select([df["殘差z"] >= Z_CUT, df["殘差z"] <= -Z_CUT], ["明顯偏貴", "明顯划算"], "正常")

    # ---------- B. 同地段行情 ----------
    df["路段"] = df["土地位置建物門牌"].map(road_of)
    df["地段鍵"] = df["行政區"] + df["路段"].fillna("")
    peer = df[ref_mask].groupby(["地段鍵", "出租型態"])["每坪月租"].agg(地段中位數="median", 地段筆數="size")
    dist = df[ref_mask].groupby(["行政區", "出租型態"])["每坪月租"].agg(區中位數="median")
    df = df.join(peer, on=["地段鍵", "出租型態"]).join(dist, on=["行政區", "出租型態"])
    use_road = df["地段筆數"] >= PEER_MIN_N
    df["行情基準"] = np.where(use_road, "同路段", "同行政區")
    df["地段行情每坪"] = np.where(use_road, df["地段中位數"], df["區中位數"])
    df["地段偏離"] = df["每坪月租"] / df["地段行情每坪"] - 1
    say(f"路段解析成功 {df['路段'].notna().mean():.1%}；以同路段為基準 {use_road.mean():.1%}，其餘用同行政區")

    # ---------- C. Isolation Forest ----------
    feats = pd.DataFrame({
        "殘差z": df["殘差z"],
        "地段偏離": np.log1p(df["地段偏離"].clip(lower=-0.95)),
        "log坪數": np.log(df["坪數"]),
        "屋齡": df["屋齡"].fillna(df["屋齡"].median()),
        "租期月數": df["租期月數"].clip(upper=60),
        "樓層比": df["樓層比"].fillna(df["樓層比"].median()).clip(-1, 1.5),
    })
    iso = IsolationForest(n_estimators=300, contamination=IF_CONTAMINATION, random_state=SEED, n_jobs=-1)
    df["IF異常"] = (iso.fit_predict(feats) == -1).astype(int)
    df["IF分數"] = -iso.score_samples(feats)  # 越大越異常
    df["高信心異常"] = ((df["明顯異常"] != "正常") & (df["IF異常"] == 1)).astype(int)

    # ---------- 可能原因（規則標籤，供解讀與人工抽查） ----------
    remark = df["備註"].fillna("")
    reasons = {
        "面積登錄問題": (df["僅租部分面積"] == 1) | (df["面積含車位"] == 1) | (df["含增建或未登記"] == 1)
                    | remark.str.contains("此次租賃面積|共隔"),
        "續租沿用舊租金": df["續租"] == 1,
        "租金含其他費用": (df["租金含管理費"] == 1) | (df["租金含稅"] == 1) | remark.str.contains("租金總額含"),
        "多人共同承租": df["多人共同承租"] == 1,
        "社宅包租代管": df["社會住宅包租代管"] == 1,
        "租金折扣或免租期": remark.str.contains("免租|扣除|折扣|優惠|減收|減免"),
    }
    for k, v in reasons.items():
        df[f"原因_{k}"] = v.astype(int)
    df["可能原因"] = [
        "、".join(k for k in reasons if r[f"原因_{k}"]) or "無明顯備註原因"
        for _, r in df[[f"原因_{k}" for k in reasons]].iterrows()
    ]

    report(df, reasons)
    figures(df)

    keep = ["編號", "縣市", "行政區", "路段", "土地位置建物門牌", "租賃日期", "出租型態", "建物型態",
            "坪數", "屋齡", "月租金", "預測月租", "合理下限", "合理上限", "每坪月租", "地段行情每坪", "行情基準",
            "地段偏離", "殘差比", "殘差z", "三級判斷", "明顯異常", "IF異常", "IF分數", "高信心異常",
            "社會住宅包租代管", "租賃住宅服務", "續租", "可能原因", "備註"]
    out = df[keep].copy()
    for c, n in [("地段偏離", 3), ("殘差比", 3), ("殘差z", 2), ("IF分數", 3), ("預測月租", 0),
                 ("合理下限", 0), ("合理上限", 0), ("地段行情每坪", 0)]:
        out[c] = out[c].round(n)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    sample = pd.concat([
        out[out["明顯異常"] == "明顯偏貴"].sample(25, random_state=SEED),
        out[out["明顯異常"] == "明顯划算"].sample(25, random_state=SEED),
    ])
    sample.insert(0, "人工判斷（資料錯誤／真實偏離／不確定）", "")
    sample.to_csv(SAMPLE, index=False, encoding="utf-8-sig")
    say(f"\n已輸出：{OUT.relative_to(ROOT).as_posix()}、{SAMPLE.relative_to(ROOT).as_posix()}（50 筆待人工抽查）")
    REPORT.write_text("\n".join(log), encoding="utf-8")


def report(df: pd.DataFrame, reasons: dict) -> None:
    n = len(df)
    say("\n== 三級判斷（實際租金 vs 80% 合理區間） ==")
    say(df["三級判斷"].value_counts().reindex(["划算", "合理", "偏貴"]).map(
        lambda v: f"{v:,}（{v / n:.1%}）").to_string())

    say(f"\n== 明顯異常（模型殘差 |robust z| ≥ {Z_CUT}） ==")
    vc = df["明顯異常"].value_counts()
    for k in ["明顯偏貴", "明顯划算"]:
        sub = df[df["明顯異常"] == k]
        say(f"  {k}: {vc.get(k, 0):,} 筆（{vc.get(k, 0) / n:.1%}），實際租金中位數為預測的 "
            f"{(sub['月租金'] / sub['預測月租']).median():.2f} 倍")
    say(f"  Isolation Forest 標記 {df['IF異常'].sum():,} 筆；與殘差異常重疊（高信心異常）{df['高信心異常'].sum():,} 筆")
    only_if = df[(df["IF異常"] == 1) & (df["明顯異常"] == "正常")]
    say(f"  只有 IF 抓到、殘差正常的 {len(only_if):,} 筆：坪數中位數 {only_if['坪數'].median():.1f}（全體 {df['坪數'].median():.1f}），"
        f"租期中位數 {only_if['租期月數'].median():.0f} 月（全體 {df['租期月數'].median():.0f}），"
        f"屋齡中位數 {only_if['屋齡'].median():.0f} 年（全體 {df['屋齡'].median():.0f}）→ 屬於條件罕見而非租金異常")

    say("\n== 兩種基準的比較：同地段行情 vs 模型 ==")
    big = df["地段偏離"].abs() >= 0.5
    say(f"  偏離同地段行情 ±50% 以上：{big.sum():,} 筆（{big.mean():.1%}）")
    say(f"  其中模型認為合理（|z| < {Z_CUT}）的比例：{(big & (df['明顯異常'] == '正常')).sum() / big.sum():.1%}"
        " → 大多數「看起來偏離地段行情」的案件，其實可由坪數、屋齡、社宅等條件解釋")
    say(f"  地段偏離與模型殘差的相關：{df['地段偏離'].corr(df['殘差比'], method='spearman'):.2f}")

    say("\n== 同地段租金浮動：同路段同型態、樣本 ≥ 20 的路段 ==")
    g = df[df["行情基準"] == "同路段"].groupby(["地段鍵", "出租型態"])["每坪月租"]
    disp = pd.DataFrame({"筆數": g.size(), "中位數": g.median(),
                         "P90/P10": g.quantile(0.9) / g.quantile(0.1)})
    disp = disp[disp["筆數"] >= 20]
    say(f"  路段數 {len(disp):,}；同路段內 P90/P10 倍數中位數 {disp['P90/P10'].median():.2f} 倍")
    say("  浮動最大的 10 個路段：")
    say(disp.sort_values("P90/P10", ascending=False).head(10).round(1).to_string())

    say("\n== 異常案件的特徵（各標記在各組中的比例；倍數＝相對正常組） ==")
    groups = {"明顯划算": df["明顯異常"] == "明顯划算", "正常": df["明顯異常"] == "正常",
              "明顯偏貴": df["明顯異常"] == "明顯偏貴"}
    rows = []
    for k in reasons:
        col = f"原因_{k}"
        base = df.loc[groups["正常"], col].mean()
        r = {"特徵": k}
        for gname, m in groups.items():
            v = df.loc[m, col].mean()
            r[gname] = f"{v:.1%}" + (f"（×{v / base:.1f}）" if gname != "正常" and base > 0 else "")
        rows.append(r)
    say(pd.DataFrame(rows).set_index("特徵").to_string())

    for gname in ["明顯划算", "明顯偏貴"]:
        say(f"\n{gname}：出租型態分布 vs 全體")
        a = df.loc[groups[gname], "出租型態"].value_counts(normalize=True)
        b = df["出租型態"].value_counts(normalize=True)
        say(pd.DataFrame({gname: a, "全體": b}).fillna(0).map("{:.1%}".format).to_string())
        say(f"{gname}：租賃住宅服務分布")
        say(df.loc[groups[gname], "租賃住宅服務"].value_counts(normalize=True).map("{:.1%}".format).to_string())
        say(f"{gname}：可能原因（前 8）")
        say(df.loc[groups[gname], "可能原因"].value_counts().head(8).to_string())

    say("\n== 備註關鍵詞：在異常組出現的比例 vs 正常組 ==")
    kws = ["續租", "租金總額含", "部分範圍", "多人共同承租", "社會住宅", "增建", "車位", "稅", "補充保費",
           "免租", "扣除", "網路費", "電費", "管理費"]
    remark = df["備註"].fillna("")
    rows = []
    for kw in kws:
        has = remark.str.contains(kw)
        rows.append({"關鍵詞": kw, **{g: f"{has[m].mean():.1%}" for g, m in groups.items()}})
    say(pd.DataFrame(rows).set_index("關鍵詞").to_string())

    say("\n== 各行政區明顯異常比例（筆數 ≥ 500，依偏貴＋划算比例排序前 10） ==")
    t = df.groupby("行政區").agg(筆數=("編號", "size"),
                              偏貴=("明顯異常", lambda s: (s == "明顯偏貴").mean()),
                              划算=("明顯異常", lambda s: (s == "明顯划算").mean()))
    t = t[t["筆數"] >= 500].assign(合計=lambda x: x["偏貴"] + x["划算"]).sort_values("合計", ascending=False)
    say(t.head(10).assign(**{c: t[c].map("{:.1%}".format) for c in ["偏貴", "划算", "合計"]}).to_string())


def figures(df: pd.DataFrame) -> None:
    # 1. 殘差 z 分布與門檻
    fig, ax = plt.subplots(figsize=(8, 3.6))
    z = df["殘差z"].clip(-8, 8)
    bins = np.linspace(-8, 8, 161)
    ax.hist(z[z.abs() < Z_CUT], bins=bins, color=GRAY, alpha=0.7, label="正常")
    ax.hist(z[z >= Z_CUT], bins=bins, color=ORANGE, label=f"明顯偏貴（{(z >= Z_CUT).sum():,}）")
    ax.hist(z[z <= -Z_CUT], bins=bins, color=BLUE, label=f"明顯划算（{(z <= -Z_CUT).sum():,}）")
    for v in (-Z_CUT, Z_CUT):
        ax.axvline(v, color=INK2, linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("模型殘差 robust z 分數（超過 ±8 者併入兩端）")
    ax.set_ylabel("筆數（對數）")
    ax.set_title(f"大部分案件貼近模型行情，|z| ≥ {Z_CUT:.0f} 的少數案件為明顯偏離")
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "anomaly_01_residual_z.png")

    # 2. 預測 vs 實際，標出異常
    d = df[(df["月租金"] <= 80_000) & (df["預測月租"] <= 80_000)]
    fig, ax = plt.subplots(figsize=(6, 5.6))
    n = d[d["明顯異常"] == "正常"].sample(min(15000, (d["明顯異常"] == "正常").sum()), random_state=SEED)
    ax.scatter(n["預測月租"] / 1000, n["月租金"] / 1000, s=4, color=GRAY, alpha=0.25, linewidths=0, label="正常（抽樣）")
    for k, c in [("明顯偏貴", ORANGE), ("明顯划算", BLUE)]:
        s = d[d["明顯異常"] == k]
        ax.scatter(s["預測月租"] / 1000, s["月租金"] / 1000, s=10, color=c, alpha=0.7,
                   edgecolors=SURFACE, linewidths=0.4, label=f"{k}（全部 {(df['明顯異常'] == k).sum():,}）")
    ax.plot([0, 80], [0, 80], color=INK2, linewidth=1)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 80)
    ax.set_xlabel("模型預測月租（千元）")
    ax.set_ylabel("實際月租（千元）")
    ax.set_title("明顯偏貴與明顯划算的案件（只畫月租 8 萬以內）")
    ax.legend(frameon=False, loc="upper left", markerscale=2)
    _save(fig, "anomaly_02_scatter.png")

    # 3. 各特徵在划算／正常／偏貴組的比例
    feats = [c for c in df.columns if c.startswith("原因_")]
    labels = [c.replace("原因_", "") for c in feats]
    rates = {g: df.loc[df["明顯異常"] == g, feats].mean().values * 100
             for g in ["明顯划算", "正常", "明顯偏貴"]}
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(feats))
    for i in y:
        vals = [rates[g][i] for g in rates]
        ax.plot([min(vals), max(vals)], [i, i], color=GRAY, linewidth=2, zorder=1)
    for g, c, mk in [("明顯划算", BLUE, "o"), ("正常", INK2, "|"), ("明顯偏貴", ORANGE, "o")]:
        ax.scatter(rates[g], y, color=c, s=90 if mk == "o" else 200, marker=mk,
                   edgecolors=SURFACE if mk == "o" else None, linewidths=2 if mk == "o" else 2.5,
                   zorder=2, label=g)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("該組中帶有此特徵的比例（%）")
    ax.set_title("偏貴常伴隨面積登錄問題與租金含其他費用；划算多數找不到備註上的原因")
    ax.legend(frameon=False, loc="lower right", ncol=3)
    ax.grid(axis="y", visible=False)
    _save(fig, "anomaly_03_reasons.png")


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


if __name__ == "__main__":
    main()
