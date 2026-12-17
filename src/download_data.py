"""下載原始資料到 data/raw/。

用法（在專案根目錄）：
    python src/download_data.py

- 內政部實價登錄租賃案件：臺北市（a）與新北市（f），112S4–115S3 共 12 季
- 內政部國土測繪中心鄉鎮市區界線（畫分群地圖用，約 13 MB）
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEASONS = ["112S4", "113S1", "113S2", "113S3", "113S4", "114S1", "114S2", "114S3",
           "114S4", "115S1", "115S2", "115S3"]
LVR_URL = "https://plvr.land.moi.gov.tw/DownloadSeason?season={season}&fileName={code}_lvr_land_c.csv"
BOUNDARY_URL = ("https://maps.nlsc.gov.tw/download/"
                "%E9%84%89%E9%8E%AE%E5%B8%82%E5%8D%80%E7%95%8C%E7%B7%9A"
                "(TWD97%E7%B6%93%E7%B7%AF%E5%BA%A6).zip")


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"已存在，略過：{dest.relative_to(ROOT).as_posix()}")
        return
    print(f"下載：{dest.relative_to(ROOT).as_posix()}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        for code in ("a", "f"):
            fetch(LVR_URL.format(season=season, code=code), RAW / f"{season}_{code}_lvr_land_c.csv")

    bdir = RAW / "boundaries"
    bdir.mkdir(exist_ok=True)
    zpath = bdir / "town.zip"
    fetch(BOUNDARY_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.startswith("TOWN_MOI_") and "/" not in name:
                z.extract(name, bdir)
    print("完成。")


if __name__ == "__main__":
    main()
