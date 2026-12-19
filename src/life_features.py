"""生活機能特徵：便利商店、超市、傳統市場、餐飲、藥局、銀行。

步驟：
1. 從 OpenStreetMap（Overpass API）下載雙北生活機能設施點位
   → data/processed/taipei_newtaipei_life_pois.csv
2. 以每筆租賃案件座標（EPSG:3826）計算周邊設施數量、最近距離、多樣性與生活機能分數
   → data/processed/rentals_life_features.csv（以「編號」與 rentals_features.csv 對應）

用法（在專案根目錄）：
    python src/life_features.py            # POI 檔已存在時直接計算特徵
    python src/life_features.py --download # 重新下載 POI
"""
from __future__ import annotations

import json
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spatial_features import wgs84_to_twd97  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
POI_OUT = PROC / "taipei_newtaipei_life_pois.csv"
FEAT_OUT = PROC / "rentals_life_features.csv"
CACHE = ROOT / "data" / "raw" / "osm_life"  # 各類別原始下載快取（data/raw 不進 repo）

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
BBOX = (24.67, 121.28, 25.31, 122.01)  # 南, 西, 北, 東（涵蓋臺北市＋新北市）

# 類別 -> Overpass 篩選條件
CATEGORIES = {
    "conv": ['["shop"="convenience"]'],
    "super": ['["shop"="supermarket"]'],
    "market": ['["amenity"="marketplace"]'],
    "food": ['["amenity"~"^(restaurant|fast_food|cafe|food_court)$"]'],  # 只抓 node（見 NODE_ONLY）
    "pharm": ['["amenity"="pharmacy"]', '["shop"="chemist"]'],
    "bank": ['["amenity"="bank"]'],
}
TILES = {"food": 4}  # 餐飲點位很多，整區一次查詢常逾時，切成 4×4 區塊
NODE_ONLY = {"food"}  # 餐飲幾乎都是點位，略過 way/relation 以加快查詢
RADII = (300, 500)
LIFE_COLS = (
    [f"life_{c}_{r}m" for c in CATEGORIES for r in RADII]
    + ["life_conv_dist_m", "life_super_dist_m", "life_market_dist_m",
       "life_diversity_500m", "life_score_500m"]
)


def _ssl_context() -> ssl.SSLContext:
    # macOS 的 python.org 版 Python 預設沒有根憑證，優先使用 certifi 憑證庫
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _rows(cat: str, elements: list[dict]) -> list[dict]:
    out = []
    for el in elements:
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        if lat is None:
            continue
        tags = el.get("tags", {})
        out.append({"category": cat, "osm_id": f"{el['type']}/{el['id']}",
                    "name": tags.get("name", ""), "brand": tags.get("brand", ""),
                    "lon": lon, "lat": lat})
    return out


def _post(url: str, query: str, ctx: ssl.SSLContext) -> list[dict]:
    req = urllib.request.Request(
        url, data=urllib.parse.urlencode({"data": query}).encode(),
        headers={"User-Agent": "dm-finalproject-student/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        return json.load(resp)["elements"]


def _overpass(query: str, label: str, ctx: ssl.SSLContext, deadline_s: int = 150) -> list[dict]:
    """呼叫 Overpass；每次請求有硬性時間上限（避免連線卡住不動），失敗就換鏡像站重試。"""
    for attempt in range(10):
        url = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        box: dict = {}

        def run() -> None:
            try:
                box["ok"] = _post(url, query, ctx)
            except Exception as exc:  # noqa: BLE001
                box["err"] = exc

        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(deadline_s)
        if "ok" in box:
            return box["ok"]
        err = box.get("err", f"超過 {deadline_s}s 未完成")
        print(f"[retry {attempt + 1}] {label} @ {url.split('/')[2]}: {err}", flush=True)
        time.sleep(min(15 * (attempt + 1), 90))
    raise RuntimeError(f"Overpass download failed for {label}（已完成的部分已快取，可直接重跑）")


def download_pois() -> pd.DataFrame:
    s, w, n, e = BBOX
    ctx = _ssl_context()
    rows: list[dict] = []
    CACHE.mkdir(parents=True, exist_ok=True)
    for cat, filters in CATEGORIES.items():
        k = TILES.get(cat, 1)  # 資料量大的類別切成 k×k 小區塊分批下載
        lats, lons = np.linspace(s, n, k + 1), np.linspace(w, e, k + 1)
        n_cat = 0
        for i in range(k):
            for j in range(k):
                label = cat if k == 1 else f"{cat}_{i}{j}"
                cache_file = CACHE / f"{label}.json"
                if cache_file.exists():  # 已下載過的部分直接讀快取
                    elements = json.loads(cache_file.read_text(encoding="utf-8"))
                else:
                    box = f"({lats[i]:.4f},{lons[j]:.4f},{lats[i + 1]:.4f},{lons[j + 1]:.4f})"
                    kind = "node" if cat in NODE_ONLY else "nwr"
                    parts = "".join(f"{kind}{f}{box};" for f in filters)
                    elements = _overpass(f"[out:json][timeout:120];({parts});out center tags;", label, ctx)
                    cache_file.write_text(json.dumps(elements, ensure_ascii=False), encoding="utf-8")
                    time.sleep(5)
                rows.extend(_rows(cat, elements))
                n_cat += len(elements)
        print(f"[OK] {cat}: {n_cat:,} 筆", flush=True)
    poi = clean_pois(pd.DataFrame(rows).drop_duplicates(["category", "osm_id"]))
    x, y = wgs84_to_twd97(poi["lon"].to_numpy(), poi["lat"].to_numpy())
    poi["x_3826"], poi["y_3826"] = np.round(x, 2), np.round(y, 2)
    poi.to_csv(POI_OUT, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(poi):,} POIs -> {POI_OUT.relative_to(ROOT).as_posix()}", flush=True)
    return poi


# OSM 上被標成 shop=convenience、但並非一般便利商店的點位（取貨店、校內合作社等）
CONV_EXCLUDE = ("蝦皮", "合作社", "福利社")


def clean_pois(poi: pd.DataFrame) -> pd.DataFrame:
    """剔除不屬於該類別的點位（目前只處理便利商店類別）。"""
    text = poi["name"].fillna("") + "|" + poi["brand"].fillna("")
    bad = (poi["category"] == "conv") & text.str.contains("|".join(CONV_EXCLUDE))
    print(f"[clean] 剔除非便利商店點位 {int(bad.sum()):,} 筆（{'、'.join(CONV_EXCLUDE)}）", flush=True)
    return poi.loc[~bad].reset_index(drop=True)


def build_life_features(coords: np.ndarray, poi: pd.DataFrame) -> pd.DataFrame:
    """coords: (n, 2) EPSG:3826 公尺座標。回傳生活機能特徵 DataFrame。"""
    out = {}
    for cat in CATEGORIES:
        sub = poi.loc[poi["category"] == cat, ["x_3826", "y_3826"]].to_numpy(dtype=np.float64)
        tree = cKDTree(sub)
        for r in RADII:
            out[f"life_{cat}_{r}m"] = np.array([len(i) for i in tree.query_ball_point(coords, r)])
        if cat in ("conv", "super", "market"):
            d, _ = tree.query(coords, k=1)
            out[f"life_{cat}_dist_m"] = np.minimum(d, 3000.0)
    f = pd.DataFrame(out)
    f["life_diversity_500m"] = sum((f[f"life_{c}_500m"] > 0).astype(int) for c in CATEGORIES)
    f["life_score_500m"] = sum(np.log1p(f[f"life_{c}_500m"]) for c in CATEGORIES).round(4)
    return f[LIFE_COLS]


def main() -> None:
    poi = download_pois() if ("--download" in sys.argv or not POI_OUT.exists()) else \
        clean_pois(pd.read_csv(POI_OUT, encoding="utf-8-sig"))
    poi.to_csv(POI_OUT, index=False, encoding="utf-8-sig")
    print(poi["category"].value_counts().to_string(), flush=True)

    geo = pd.read_csv(PROC / "rentals_geocoded.csv", encoding="utf-8-sig")
    feats = build_life_features(geo[["x_3826", "y_3826"]].to_numpy(dtype=np.float64), poi)
    feats.insert(0, "編號", geo["編號"])
    feats.to_csv(FEAT_OUT, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(feats):,} rows -> {FEAT_OUT.relative_to(ROOT).as_posix()}", flush=True)
    print(feats.describe().T[["mean", "50%", "max"]].round(1).to_string())


if __name__ == "__main__":
    main()
