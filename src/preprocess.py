"""雙北實價登錄租賃資料前處理。

用法（在專案根目錄）：
    python src/preprocess.py

輸入：data/raw/<季別>_<a|f>_lvr_land_c.csv（a = 臺北市，f = 新北市）
輸出：
    data/processed/rentals_clean.csv   清理後資料（UTF-8 BOM，Excel 可直接開）
    data/processed/cleaning_log.txt    每一步篩掉多少筆
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

SQM_PER_PING = 3.30579
CITY = {"a": "臺北市", "f": "新北市"}
START_DATE = pd.Timestamp("2023-07-01")  # 近三年：只保留租賃日期在此之後的案件

RESIDENTIAL_TYPES = ["公寓", "住宅大樓", "華廈", "透天厝", "套房"]
NON_RESIDENTIAL_USES = ["商業", "工業", "事務所", "辦公", "店鋪", "廠房", "倉庫", "停車"]
# 備註含以下字眼視為特殊交易，排除
SPECIAL_REMARKS = ["親友", "員工", "特殊關係", "關係人", "日租", "短期", "含車位"]

CN_DIGIT = {"零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
            "六": 6, "七": 7, "八": 8, "九": 9}


# ---------- 小工具 ----------
def cn_to_int(s: str) -> float:
    """中文數字轉整數：五→5、十一→11、二十三→23、一百零二→102。"""
    if not s:
        return np.nan
    total, num = 0, 0
    for ch in s:
        if ch in CN_DIGIT:
            num = CN_DIGIT[ch]
        elif ch == "十":
            total += (num or 1) * 10
            num = 0
        elif ch == "百":
            total += (num or 1) * 100
            num = 0
        else:
            return np.nan
    return total + num


def parse_floor(s: str) -> float:
    """租賃層次 → 數字。取第一個樓層；地下層為負數；『全』等無法判斷者回傳 NaN。"""
    if not isinstance(s, str) or not s:
        return np.nan
    first = re.split(r"[，,、]", s)[0]
    m = re.match(r"(地下)?([零一二兩三四五六七八九十百]+)層", first)
    if not m:
        return np.nan
    n = cn_to_int(m.group(2))
    return -n if m.group(1) else n


def roc_to_date(s) -> pd.Timestamp:
    """民國年 YYYMMDD（或 YYYMM）→ 西元日期；月日不合法時取當月 1 日。"""
    s = str(s).strip()
    if not s.isdigit() or len(s) < 5:
        return pd.NaT
    s = s.zfill(7) if len(s) in (6, 7) else s
    y, m = int(s[:3]) + 1911, int(s[3:5])
    d = int(s[5:7]) if len(s) >= 7 else 1
    if not 1 <= m <= 12:
        return pd.NaT
    try:
        return pd.Timestamp(y, m, max(d, 1))
    except ValueError:
        return pd.Timestamp(y, m, 1)


def lease_months(s: str) -> float:
    """租賃期間 '1150410~1170409' → 月數。"""
    if not isinstance(s, str) or "~" not in s:
        return np.nan
    a, b = (roc_to_date(x) for x in s.split("~", 1))
    if pd.isna(a) or pd.isna(b) or b < a:
        return np.nan
    return round((b - a).days / 30.44)


def yes_no(series: pd.Series) -> pd.Series:
    return series.map({"有": 1, "無": 0}).astype("Int8")


# ---------- 主流程 ----------
def load_raw() -> pd.DataFrame:
    frames = []
    for f in sorted(RAW.glob("*_lvr_land_c.csv")):
        season, code = f.stem.split("_")[:2]
        # 第 2 列是英文欄名，跳過
        df = pd.read_csv(f, encoding="utf-8-sig", skiprows=[1], dtype=str, keep_default_na=False)
        df["縣市"] = CITY[code]
        df["資料季別"] = season
        frames.append(df)
    if not frames:
        raise SystemExit(f"找不到原始資料，請先把 CSV 放到 {RAW}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    df = load_raw()

    def step(name: str, mask: pd.Series) -> None:
        nonlocal df
        before = len(df)
        df = df[mask].copy()
        log.append(f"{name:<34} -{before - len(df):>7,}  → {len(df):>7,}")

    log.append(f"{'原始筆數':<34} {len(df):>17,}")
    step("移除重複編號", ~df["編號"].duplicated())

    # 1. 只留住宅、不含車位
    step("交易標的只留『租賃房屋』（不含車位）", df["交易標的"].eq("租賃房屋"))
    step("建物型態為住宅類", df["建物型態"].str.contains("|".join(RESIDENTIAL_TYPES)))
    step("主要用途非商業/工業/事務所",
         ~df["主要用途"].str.contains("|".join(NON_RESIDENTIAL_USES)))
    step("排除整棟出租（租賃層次為『全』）", ~df["租賃層次"].str.contains("全"))
    n_bldg = pd.to_numeric(df["租賃筆棟數"].str.extract(r"建物(\d+)")[0], errors="coerce")
    step("排除一次租多棟建物（租金為加總）", ~(n_bldg > 1))
    step("出租型態有填寫", df["出租型態"].ne(""))

    # 2. 特殊交易
    step("備註排除親友/員工/日租/含車位等",
         ~df["備註"].str.contains("|".join(SPECIAL_REMARKS)))

    # 3. 型別轉換與衍生欄位
    df["租賃日期"] = df["租賃年月日"].map(roc_to_date)
    step("租賃日期在 2023-07 之後", df["租賃日期"] >= START_DATE)

    df["月租金"] = pd.to_numeric(df["總額元"], errors="coerce")
    df["坪數"] = pd.to_numeric(df["建物總面積平方公尺"], errors="coerce") / SQM_PER_PING
    step("月租金與坪數皆 > 0", (df["月租金"] > 0) & (df["坪數"] > 0))
    df["每坪月租"] = df["月租金"] / df["坪數"]

    built = df["建築完成年月"].map(roc_to_date)
    df["屋齡"] = ((df["租賃日期"] - built).dt.days / 365.25).round(1)
    df.loc[df["屋齡"] < 0, "屋齡"] = np.nan  # 登錄錯誤

    df["樓層"] = df["租賃層次"].map(parse_floor)
    df["總樓層數"] = pd.to_numeric(df["總樓層數"], errors="coerce")
    df["樓層比"] = (df["樓層"] / df["總樓層數"]).where(df["總樓層數"] > 0)
    df["房"] = pd.to_numeric(df["建物現況格局-房"], errors="coerce")
    df["廳"] = pd.to_numeric(df["建物現況格局-廳"], errors="coerce")
    df["衛"] = pd.to_numeric(df["建物現況格局-衛"], errors="coerce")

    for col, new in [("建物現況格局-隔間", "有隔間"), ("有無管理組織", "有管理組織"),
                     ("有無附傢俱", "附傢俱"), ("有無電梯", "有電梯"), ("有無管理員", "有管理員")]:
        df[new] = yes_no(df[col])
    # 建物型態本身就說明有無電梯，補缺值
    df.loc[df["有電梯"].isna() & df["建物型態"].str.contains("有電梯"), "有電梯"] = 1
    df.loc[df["有電梯"].isna() & df["建物型態"].str.contains("無電梯"), "有電梯"] = 0

    equip = df["附屬設備"].fillna("")
    df["設備數"] = equip.map(lambda s: len([x for x in s.split("、") if x]))
    for item in ["冷氣", "熱水器", "洗衣機", "冰箱", "網路", "有線電視", "瓦斯"]:
        df[f"設備_{item}"] = equip.str.contains(item).astype("Int8")

    df["租期月數"] = df["租賃期間"].map(lease_months)
    step("租期至少 1 個月", ~(df["租期月數"] < 1))
    df["租賃年"] = df["租賃日期"].dt.year
    df["租賃季"] = df["租賃日期"].dt.to_period("Q").astype(str)

    # 備註旗標：保留，供異常偵測分析（例如期中回饋提到的補助、節稅）
    remark = df["備註"]
    df["續租"] = remark.str.contains("續租").astype("Int8")
    df["多人共同承租"] = remark.str.contains("多人共同承租").astype("Int8")
    df["租金含管理費"] = remark.str.contains("含管理費").astype("Int8")
    df["租金含稅"] = remark.str.contains("含稅|所得稅|補充保費").astype("Int8")
    df["含增建或未登記"] = remark.str.contains("增建|未登記").astype("Int8")
    df["僅租部分面積"] = remark.str.contains("部分範圍").astype("Int8")
    # 坪數含未租的車位面積 → 每坪月租被低估
    df["面積含車位"] = remark.str.contains("含有車位面積").astype("Int8")
    df["社會住宅包租代管"] = (df["租賃住宅服務"].str.contains("社會住宅")
                          | remark.str.contains("社會住宅")).astype("Int8")
    df["租賃住宅服務"] = df["租賃住宅服務"].replace("", "未填")

    # 4. 極端值：硬性範圍去掉明顯登錄錯誤；
    #    各出租型態每坪月租 0.5%/99.5% 兩端只標記不刪除——
    #    建模時排除，異常偵測（偏離行情分析）仍看得到。
    step("坪數 1–200 坪", df["坪數"].between(1, 200))
    step("月租金 2,000–300,000 元", df["月租金"].between(2_000, 300_000))
    q = df.groupby("出租型態")["每坪月租"].quantile([0.005, 0.995]).unstack()
    lo = df["出租型態"].map(q[0.005])
    hi = df["出租型態"].map(q[0.995])
    df["極端每坪月租"] = (~df["每坪月租"].between(lo, hi)).astype("Int8")
    log.append(f"{'（標記）每坪月租極端值，未刪除':<34} {int(df['極端每坪月租'].sum()):>7,} 筆")

    keep = [
        "編號", "縣市", "鄉鎮市區", "土地位置建物門牌", "資料季別", "租賃日期", "租賃年", "租賃季",
        "月租金", "坪數", "每坪月租",
        "出租型態", "建物型態", "主要用途", "主要建材", "租賃住宅服務",
        "屋齡", "樓層", "總樓層數", "樓層比", "房", "廳", "衛",
        "有隔間", "有管理組織", "附傢俱", "有電梯", "有管理員",
        "設備數", *[c for c in df.columns if c.startswith("設備_")],
        "租期月數",
        "續租", "多人共同承租", "租金含管理費", "租金含稅", "含增建或未登記", "僅租部分面積",
        "社會住宅包租代管", "面積含車位", "極端每坪月租", "備註",
    ]
    df = df[keep].sort_values("租賃日期").reset_index(drop=True)
    df["坪數"] = df["坪數"].round(2)
    df["每坪月租"] = df["每坪月租"].round(1)

    df.to_csv(OUT / "rentals_clean.csv", index=False, encoding="utf-8-sig")

    # 5. 紀錄
    log.append("")
    log.append(f"最終筆數：{len(df):,}（臺北 {(df['縣市'] == '臺北市').sum():,}／新北 {(df['縣市'] == '新北市').sum():,}）")
    log.append(f"租賃日期：{df['租賃日期'].min():%Y-%m-%d} ~ {df['租賃日期'].max():%Y-%m-%d}")
    log.append("")
    log.append("缺失值比例：")
    na = df.isna().mean().sort_values(ascending=False)
    for c, v in na[na > 0].items():
        log.append(f"  {c:<12} {v:6.1%}")
    log.append("")
    log.append("各出租型態每坪月租（中位數）與筆數：")
    g = df.groupby("出租型態").agg(筆數=("月租金", "size"), 月租中位數=("月租金", "median"),
                               坪數中位數=("坪數", "median"), 每坪月租中位數=("每坪月租", "median"))
    log.append(g.round(1).to_string())
    text = "\n".join(log)
    (OUT / "cleaning_log.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
