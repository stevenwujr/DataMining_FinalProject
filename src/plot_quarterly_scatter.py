"""以年份分面子圖（2x2 Subplots）與散佈圖（Scatter Plot）檢視全體雙北租屋資料的季度變化與季節性關係。

用法（在專案根目錄）：
    python src/plot_quarterly_scatter.py

輸入：data/processed/rentals_clean.csv
輸出：
    reports/figures/eda_09_quarterly_unit_rent_scatter.png     每坪月租（各年度 Q1-Q4 散佈圖＋季度中位數）
    reports/figures/eda_10_quarterly_monthly_rent_scatter.png  月租金（各年度 Q1-Q4 散佈圖＋季度中位數）
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda import BLUE, CITY_COLOR, GRAY, INK, INK2, ORANGE, SURFACE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_clean.csv"
FIG = ROOT / "reports" / "figures"


def compute_quarter_pos(dates: pd.Series) -> pd.Series:
    """將日期映射至 [1.0, 5.0) 區間：Q1=[1,2), Q2=[2,3), Q3=[3,4), Q4=[4,5)。"""
    q = dates.dt.quarter
    q_start = pd.to_datetime(
        dates.dt.year.astype(str) + "-" + ((q - 1) * 3 + 1).astype(str).str.zfill(2) + "-01"
    )
    next_q_start = q_start + pd.offsets.DateOffset(months=3)
    frac = (dates - q_start).dt.days / (next_q_start - q_start).dt.days
    return q + frac


def plot_yearly_quarterly_scatter(
    df: pd.DataFrame,
    y_col: str,
    y_label: str,
    y_max: float,
    y_scale: float,
    title: str,
    out_name: str,
) -> None:
    years = sorted(df["租賃年"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), sharex=True, sharey=True)
    axes = axes.ravel()

    # 為了不讓散佈點互相遮蓋順序偏差，先做一次固定亂數洗牌
    shuffled = df.sample(frac=1.0, random_state=42)

    for ax, yr in zip(axes, years):
        sub_all = shuffled[shuffled["租賃年"] == yr]
        sub_vis = sub_all[sub_all[y_col] <= y_max]

        # 畫出全體資料散佈點（依縣市著色）
        for city in ("新北市", "臺北市"):
            c_df = sub_vis[sub_vis["縣市"] == city]
            if len(c_df) == 0:
                continue
            ax.scatter(
                c_df["quarter_pos"],
                c_df[y_col] / y_scale,
                s=4.5,
                alpha=0.14,
                color=CITY_COLOR[city],
                linewidths=0,
                rasterized=True,
                label=f"{city}（散佈點）" if yr == years[0] else None,
            )

        # 疊加各季度中位數折線與標註（依全部該年案件計算，含極端值以反映全貌）
        yr_raw = df[df["租賃年"] == yr]
        for city, marker, offset_y in (("臺北市", "o", 0.04), ("新北市", "s", -0.065)):
            med = yr_raw[yr_raw["縣市"] == city].groupby("q_num")[y_col].median()
            if len(med) == 0:
                continue
            xs = med.index.to_numpy() + 0.5
            ys = med.to_numpy() / y_scale
            ax.plot(
                xs, ys,
                color=CITY_COLOR[city],
                linewidth=2.4,
                marker=marker,
                markersize=6.5,
                markeredgecolor="white",
                markeredgewidth=1.0,
                zorder=5,
                label=f"{city} 季度中位數" if yr == years[0] else None,
            )
            for x_val, y_val in zip(xs, ys):
                txt = f"{y_val:,.0f}" if y_scale == 1 else f"{y_val:.1f}k"
                ax.text(
                    x_val,
                    y_val + (y_max / y_scale) * offset_y,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=CITY_COLOR[city],
                    bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.82),
                    zorder=6,
                )

        # 季度分隔虛線與標題
        for b in (2.0, 3.0, 4.0):
            ax.axvline(b, color=GRAY, linestyle="--", linewidth=0.8, alpha=0.65)

        n_yr = len(yr_raw)
        qs_avail = sorted(yr_raw["q_num"].unique())
        q_span = f"Q{qs_avail[0]}–Q{qs_avail[-1]}" if len(qs_avail) > 1 else f"Q{qs_avail[0]}"
        ax.set_title(f"{yr} 年（{q_span}，共 {n_yr:,} 筆）", fontsize=12, fontweight="bold", loc="left")
        ax.set_xlim(1.0, 5.0)
        ax.set_xticks([1.5, 2.5, 3.5, 4.5], ["Q1\n(1–3月)", "Q2\n(4–6月)", "Q3\n(7–9月)", "Q4\n(10–12月)"])
        ax.set_ylim(0, y_max / y_scale)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(y_label)
    axes[2].set_ylabel(y_label)
    axes[2].set_xlabel("季度（依實際租賃日期連續定位）")
    axes[3].set_xlabel("季度（依實際租賃日期連續定位）")

    # 統一圖例置於上方
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False, fontsize=9.8)
    fig.suptitle(title, fontsize=14.5, fontweight="bold", y=0.995, color=INK)

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    out_path = FIG / out_name
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["租賃日期"])
    df["q_num"] = df["租賃日期"].dt.quarter
    df["quarter_pos"] = compute_quarter_pos(df["租賃日期"])

    # 輸出兩張 2x2 年度季度散佈圖
    plot_yearly_quarterly_scatter(
        df=df,
        y_col="每坪月租",
        y_label="每坪月租（元／坪）",
        y_max=3500.0,
        y_scale=1.0,
        title="雙北租屋全體資料：各年度季度（Q1–Q4）每坪月租散佈圖與季度中位數趨勢",
        out_name="eda_09_quarterly_unit_rent_scatter.png",
    )
    plot_yearly_quarterly_scatter(
        df=df,
        y_col="月租金",
        y_label="月租金（千元）",
        y_max=90000.0,
        y_scale=1000.0,
        title="雙北租屋全體資料：各年度季度（Q1–Q4）月租金散佈圖與季度中位數趨勢",
        out_name="eda_10_quarterly_monthly_rent_scatter.png",
    )

    # 印出各年度季度統計表
    summary = (
        df.groupby(["租賃年", "q_num", "縣市"])
        .agg(筆數=("月租金", "size"), 每坪中位數=("每坪月租", "median"), 月租中位數=("月租金", "median"))
        .reset_index()
    )
    print("\n=== 各年度季度統計（全體 114,907 筆） ===")
    print(summary.to_string(index=False))

    # 季節性彙總（跨年度同一季度平均筆數與中位數，僅用完整年度 2024–2025 避免頭尾不全偏差）
    full_yrs = df[df["租賃年"].isin([2024, 2025])]
    season = (
        full_yrs.groupby(["q_num", "縣市"])
        .agg(兩年總筆數=("月租金", "size"), 每坪中位數=("每坪月租", "median"), 月租中位數=("月租金", "median"))
        .reset_index()
    )
    print("\n=== 完整年度（2024–2025）各季度季節性彙總 ===")
    print(season.to_string(index=False))


if __name__ == "__main__":
    main()
