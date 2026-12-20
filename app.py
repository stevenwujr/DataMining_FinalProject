"""租金合理性檢查小工具（Streamlit — Model B ＋ 生活機能版）

啟動（在專案根目錄）：
    streamlit run app.py
"""
import math
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).parent / "src"))
from map_ui import COLOR, LAYERS, base_map, poi_layer  # noqa: E402
from rent_checker import EQUIPMENT, RentChecker  # noqa: E402

st.set_page_config(page_title="這間房開價合理嗎？", page_icon="🏠", layout="wide")

VERDICT_STYLE = {
    "偏貴": ("#eb6834", "高於合理區間上限"),
    "合理": ("#52514e", "落在合理區間內"),
    "划算": ("#2a78d6", "低於合理區間下限"),
}
MODES = ["地圖點選", "路段", "捷運站", "全區典型位置"]
HISTORY_MAX = 5
MRT_NEAR, MRT_ALL = "鄰近", "全部"  # 捷運站「範圍」選單的兩個固定選項，其餘為各路線名稱
# 網站選項 -> 模型訓練時的「租賃住宅服務」類別（「一般包租」僅 683 筆，不另列，歸入不確定）
SERVICES = {
    "一般（不確定就選這個）": "未填",
    "一般轉租（向業者承租，業者再轉租給你）": "一般轉租",
    "一般代管（向房東承租，業者代為管理）": "一般代管",
    "社會住宅包租代管": "社會住宅代管",
}


@st.cache_resource
def load_checker() -> RentChecker:
    return RentChecker()


rc = load_checker()
ss = st.session_state
# 搜尋紀錄按鈕靠左對齊、換行時不置中
st.markdown("""<style>
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]{justify-content:flex-start;text-align:left;width:100%}
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] p{text-align:left}
</style>""", unsafe_allow_html=True)


def dist_m(a: tuple, b: tuple) -> float:
    """兩個 (lat, lon) 之間的近似距離（公尺）。"""
    dy = (a[0] - b[0]) * 111_320
    dx = (a[1] - b[1]) * 111_320 * math.cos(math.radians(a[0]))
    return math.hypot(dx, dy)


# ---------------- 狀態初始化 ----------------
if "search" not in ss:
    ss.city, ss.district, ss.mode = "臺北市", "大安區", "路段"
    ss.history, ss.flash = [], None
    ss.search = None          # 目前搜尋點（估價位置）
    ss.view = None            # 地圖目前中心 (lat, lon)
    ss.map_nonce = 0          # 需要把地圖「拉回」某個位置時 +1，讓地圖元件以新位置重建


def set_search(loc: dict, city: str, district: str, record: bool = True) -> None:
    """更新搜尋點、地圖中心與搜尋紀錄。"""
    ss.search = {**loc, "city": city, "district": district}
    ss.view = (loc["lat"], loc["lon"])
    ss.map_nonce += 1
    if record:
        item = {"mode": ss.mode, "city": city, "district": district, "road": ss.get("road"),
                "mrt_scope": ss.get("mrt_scope", MRT_NEAR), "station": loc.get("station"), "search": ss.search}
        ss.history = [h for h in ss.history
                      if dist_m((h["search"]["lat"], h["search"]["lon"]), ss.view) > 5][-(HISTORY_MAX - 1):] + [item]


# ---------------- 側邊欄回呼 ----------------
def on_city() -> None:
    ss.district = rc.districts(ss.city)[0]
    on_district()


def on_district() -> None:
    if ss.mode == "捷運站":  # 手動換區：回到「鄰近的捷運站」，車站改用新行政區的預設站
        ss.mrt_scope, ss.mrt, ss.mrt_all = MRT_NEAR, None, None
    if ss.mode == "地圖點選":  # 地圖模式下手動換區：把搜尋點移到該區典型位置
        loc = rc.resolve_location(ss.city, ss.district, "全區典型位置")
        set_search({**loc, "mode": "地圖點選", "label": f"{ss.city}{ss.district}（行政區中心）"},
                   ss.city, ss.district)


def estimate_here() -> None:
    if not ss.view:
        return
    loc = rc.locate(*ss.view)
    if loc is None:
        ss.flash = "這個位置附近沒有足夠的租屋成交資料，無法估價。請把地圖移到有住宅的地方。"
        return
    ss.mode, ss.city, ss.district = "地圖點選", loc["city"], loc["district"]
    set_search(loc, loc["city"], loc["district"])


def go_back() -> None:
    if ss.search:
        ss.view = (ss.search["lat"], ss.search["lon"])
        ss.map_nonce += 1


def is_current(h: dict) -> bool:
    s = ss.search
    return bool(s) and h.get("mode") == s.get("mode") and dist_m((h["lat"], h["lon"]), (s["lat"], s["lon"])) < 5


def map_action(fn) -> None:
    """地圖下方按鈕：在片段內按下，需要整頁重跑才會更新側欄與估價。"""
    fn()
    ss.full_rerun = True


def restore(i: int) -> None:
    h = ss.history[i]
    ss.mode, ss.city, ss.district = h["mode"], h["city"], h["district"]
    if h["road"]:
        ss.road = h["road"]
    if h.get("station"):
        ss.mrt_scope = h.get("mrt_scope", MRT_NEAR)
        ss.mrt, ss.mrt_all = (None, h["station"]) if ss.mrt_scope == MRT_ALL else (h["station"], None)
    set_search(h["search"], h["city"], h["district"], record=False)


# ---------------- 捷運站選單 ----------------
def mrt_options(scope: str) -> list[str]:
    if scope == MRT_NEAR:
        return rc.mrt_nearby(ss.city, ss.district)
    if scope == MRT_ALL:
        return rc.mrt_all()
    return rc.mrt_line(scope)


def mrt_default(scope: str, opts: list[str]) -> str | None:
    """預設車站：只挑目前行政區內的站，避免系統自己切換行政區；找不到就留空讓使用者選。"""
    if scope != MRT_NEAR:
        return None
    st_ = rc.stations
    return next((k for k in opts if st_.at[k, "city"] == ss.city and st_.at[k, "district"] == ss.district), None)


def scope_label(scope: str) -> str:
    if scope == MRT_NEAR:
        return "📍 鄰近的捷運站"
    if scope == MRT_ALL:
        return "🔍 全部車站（依站名搜尋）"
    return f"🚇 {scope}（{len(rc.mrt_line(scope))} 站）"


def on_scope() -> None:
    """換範圍：目前的車站若在新清單裡就保留，否則用預設（或留空）。"""
    cur = (ss.search or {}).get("station")
    ss.mrt_all = None
    if ss.mrt_scope != MRT_ALL:
        opts = mrt_options(ss.mrt_scope)
        ss.mrt = cur if cur in opts else mrt_default(ss.mrt_scope, opts)


def on_station(key: str) -> None:
    """選到別區（或別縣市）的站：縣市、行政區跟著切換，估價才會用對的行政區。"""
    k = rc.station_key(ss.get(key))
    if not k:
        return
    ss.user_pick = True  # 使用者親自選的站：即使前一個搜尋點是典型位置，也要記入搜尋紀錄
    r = rc.stations.loc[k]
    if (r["city"], r["district"]) != (ss.city, ss.district):
        ss.city, ss.district = r["city"], r["district"]
        ss.mrt_note = f"「{r['name']}」在{r['city']}{r['district']}，行政區已切換為{r['district']}。"


# ---------------- 輸入 ----------------
with st.sidebar:
    st.header("物件條件")
    st.radio("縣市（地圖點選時自動判斷）", ["臺北市", "新北市"], horizontal=True, key="city", on_change=on_city)
    st.selectbox("行政區", rc.districts(ss.city), key="district", on_change=on_district)
    city, district = ss.city, ss.district

    st.subheader("微區位定位")
    mode = st.radio("定位方式", MODES, horizontal=True, key="mode")
    selection = None
    if mode == "路段":
        selection = st.selectbox("選擇路段（依實價成交量排序，以整條路沿線統計）",
                                 rc.roads(city, district), key="road")
    elif mode == "捷運站":
        scopes = [MRT_NEAR, MRT_ALL] + rc.mrt_line_names
        if ss.get("mrt_scope") not in scopes:
            ss.mrt_scope = MRT_NEAR
        scope = st.selectbox("範圍", scopes, key="mrt_scope", format_func=scope_label,
                             filter_mode=None, on_change=on_scope)
        opts = mrt_options(scope)
        fmt = lambda k: rc.station_label(k, city, with_lines=scope in (MRT_NEAR, MRT_ALL))  # noqa: E731
        if scope == MRT_ALL:
            ss.mrt_all = rc.station_key(ss.get("mrt_all"))  # 統一成車站代號
            if ss.mrt_all not in opts:
                ss.mrt_all = None
            selection = st.selectbox("輸入站名搜尋", opts, key="mrt_all", format_func=fmt,
                                     placeholder="輸入站名，例如：象山", filter_mode="prefix",
                                     on_change=on_station, args=("mrt_all",))
        else:
            ss.mrt = rc.station_key(ss.get("mrt"))  # 統一成車站代號
            if ss.mrt not in opts:
                ss.mrt = mrt_default(scope, opts)
            selection = st.selectbox("捷運站", opts, key="mrt", format_func=fmt, filter_mode=None,
                                     placeholder="選擇車站", on_change=on_station, args=("mrt",))
            if scope == MRT_NEAR and mrt_default(scope, opts) is None:
                st.caption(f"{district}沒有捷運站，選單列出最近的車站；選擇後會切換到車站所在的行政區。")
        selection = rc.station_key(selection)
        if ss.get("mrt_note"):
            st.info(ss.pop("mrt_note"))
    elif mode == "全區典型位置":
        st.caption("行政區概估：典型位置無法代表整區，生活機能不顯示店數。")
    else:
        st.caption("拖曳地圖讓灰色圖釘對準房子，再按「在這裡估價」。")

    # 依定位方式決定搜尋點
    if mode == "地圖點選":
        if ss.search is None:
            loc = rc.resolve_location(city, district, "全區典型位置")
            set_search({**loc, "mode": "地圖點選", "label": f"{city}{district}（行政區中心）"}, city, district)
        elif ss.search.get("mode") != "地圖點選":  # 從其他模式切換過來：沿用目前位置
            ss.search = {**ss.search, "mode": "地圖點選"}
    elif mode == "捷運站" and not selection:
        # 還沒選車站：同一區就維持原本的搜尋點，換了區則先放在行政區典型位置
        s = ss.search
        if s is None or (s["city"], s["district"]) != (city, district):
            set_search(rc.resolve_location(city, district, "全區典型位置"), city, district, record=False)
    else:
        loc = rc.resolve_location(city, district, mode, selection)
        s = ss.search
        if (s is None or s.get("mode") != loc["mode"]
                or dist_m((s["lat"], s["lon"]), (loc["lat"], loc["lon"])) > 1):
            # 只切換定位方式（系統自動帶入第一個選項）不記入搜尋紀錄；使用者自己選路段／車站／行政區才記
            set_search(loc, city, district,
                       record=s is None or s.get("mode") == loc["mode"] or ss.pop("user_pick", False))
        ss.pop("user_pick", None)
    search = ss.search

    box = st.container(border=True)
    box.markdown(f"🔴 **目前搜尋點**　{search['label']}")
    box.caption(f"{search['lat']:.5f}, {search['lon']:.5f}")
    b1, b2 = st.columns(2)
    b1.button("📍 在這裡估價", on_click=estimate_here, type="primary", width="stretch",
              help="以地圖畫面中心（灰色圖釘）重新估價")
    b2.button("↩ 回到搜尋點", on_click=go_back, width="stretch", help="地圖移回紅色搜尋點")
    if ss.flash:
        st.warning(ss.flash)
    if ss.history:
        with st.expander(f"搜尋紀錄（{len(ss.history)}）", expanded=False):
            for i in range(len(ss.history) - 1, -1, -1):
                h = ss.history[i]["search"]
                current = is_current(h)
                st.button(("📍 " if current else "") + h["label"], key=f"hist_{i}",
                          on_click=restore, args=(i,), type="tertiary", disabled=current,
                          help=f"座標 {h['lat']:.5f}, {h['lon']:.5f}" + ("（目前搜尋點）" if current else ""))

    st.subheader("房屋規格")
    rent_type = st.selectbox("出租型態", ["整棟(戶)出租", "獨立套房", "分租套房", "分租雅房", "分層出租"], index=1)
    building = st.selectbox("建物型態", ["公寓(5樓含以下無電梯)", "華廈(10層含以下有電梯)",
                                       "住宅大樓(11層含以上有電梯)", "透天厝", "套房(1房1廳1衛)"], index=1)
    c1, c2 = st.columns(2)
    ping = c1.number_input("坪數", min_value=1.0, max_value=150.0, value=10.0, step=0.5)
    age = c2.number_input("屋齡（年）", min_value=0.0, max_value=80.0, value=30.0, step=1.0)
    floor = c1.number_input("所在樓層", min_value=-2, max_value=60, value=4)
    total_floor = c2.number_input("總樓層數", min_value=1, max_value=60, value=7)
    r1, r2, r3 = st.columns(3)
    rooms = r1.number_input("房", 0, 10, 1)
    halls = r2.number_input("廳", 0, 5, 0)
    baths = r3.number_input("衛", 0, 5, 1)

    st.subheader("設施")
    furniture = st.toggle("附傢俱", value=True)
    elevator = st.toggle("有電梯", value="有電梯" in building)
    manager = st.toggle("有管理員", value=False)
    mgmt_fee = st.toggle("租金已含管理費", value=False)
    equip = st.multiselect("附屬設備", EQUIPMENT, default=["冷氣", "熱水器", "冰箱", "洗衣機"])

    st.subheader("租約")
    service = st.selectbox(
        "租賃住宅服務", list(SERVICES),
        help="看合約上的出租人：是公司（業者）選「一般轉租」；是房東本人、但由業者管理選「一般代管」；"
             "不清楚就選第一項「一般」。社會住宅包租代管物件有政府補助，租金通常比一般行情低約兩成。")
    asking = st.number_input("開價（元／月，選填）", min_value=0, max_value=500_000, value=0, step=500)

x = {
    "縣市": city, "鄉鎮市區": district, "定位方式": mode, "位置選擇": selection,
    "出租型態": rent_type, "建物型態": building,
    "租賃住宅服務": SERVICES[service],
    "坪數": ping, "屋齡": age, "樓層": floor, "總樓層數": total_floor,
    "房": rooms, "廳": halls, "衛": baths,
    "附傢俱": int(furniture), "有電梯": int(elevator), "有管理員": int(manager),
    "租金含管理費": int(mgmt_fee), "設備": equip,
}
x["位置"] = search  # 一律以目前搜尋點估價（與地圖、側欄顯示的位置一致）
if floor > total_floor:
    st.sidebar.warning("所在樓層高於總樓層數，請確認。")

res = rc.check(x, asking or None)

# ---------------- 標題 ----------------
tm = rc.test_metrics
st.title("這間房開價合理嗎？")
st.caption(
    f"採用 **Model B ＋ 生活機能 XGBoost 模型**（83 特徵：11.4 萬筆雙北實價登錄租賃資料 ＋ 交通／醫療／學區空間特徵 ＋ "
    f"OpenStreetMap 生活機能；2026Q3 測試集 MAPE {tm.get('mape', 0):.1%}、R² {tm.get('r2', 0):.3f}）。"
)


# ---------------- 地圖（片段重跑：拖曳只更新地圖，不重算估價） ----------------
def on_map_move(key: str) -> None:
    """使用者拖曳／縮放地圖：只記下畫面中心與縮放，不改搜尋點、不重新估價。"""
    out = ss.get(key) or {}
    c = out.get("center")
    if c:
        ss.view = (c["lat"], c["lng"])


@st.fragment
def map_panel() -> None:
    if ss.pop("full_rerun", False):
        st.rerun()
    s = ss.search
    view = ss.view or (s["lat"], s["lon"])
    road_pts = rc.road_points(s["city"], s["district"], s["road"]) if s.get("mode") == "路段" else None
    m = base_map(s, rc.mrt, road_pts)  # 地圖 HTML 需保持固定，否則元件會整個重建、畫面跳回原點
    pois = rc.pois_near(*view, radius_m=500) if s.get("mode") != "全區典型位置" else rc.poi.iloc[:0].assign(dist_m=[])
    sub_cells = rc.submarket_cells_near(*view, radius_m=1200)
    key = f"map_{ss.map_nonce}"
    st_folium(
        m, key=key, height=430, use_container_width=True,
        returned_objects=["center", "zoom"], feature_group_to_add=poi_layer(pois, sub_cells),
        on_change=lambda: on_map_move(key),
    )
    off = dist_m(ss.view or view, (s["lat"], s["lon"]))
    road_legend = "　<span style='color:#2C2C2A'>●</span> 沿線成交物件"
    legend = "　".join(f"<span style='color:{c}'>{'■' if k == 'submarket' else '●'}</span> {n}"
                       for k, n, c, _ in LAYERS if k != "mrt")
    st.markdown(
        f"<div style='font-size:0.8rem;color:#5f5e5a'>{legend}　<span style='color:#E24B4A'>●</span> 搜尋點　"
        f"<span style='color:#888780'>●</span> 畫面中心"
        f"{road_legend if s.get('mode') == '路段' else ''}</div>", unsafe_allow_html=True)
    msg, b1, b2 = st.columns([4, 1.1, 1.1], vertical_alignment="center")
    if ss.flash:
        msg.warning(ss.flash)
        ss.flash = None
    elif off > 15:
        msg.warning(f"已離開搜尋點（距離約 {off:,.0f} m）：下方仍是紅色搜尋點的估價，按「在這裡估價」更新。", icon="📍")
    else:
        msg.info("目前顯示：紅色搜尋點的估價。拖曳地圖可瀏覽其他區域；點一下地圖後可用滾輪縮放。", icon="🗺️")
    b1.button("📍 在這裡估價", key="map_here", on_click=map_action, args=(estimate_here,), type="primary",
              width="stretch", help="以地圖畫面中心（灰色圖釘）重新估價")
    b2.button("↩ 回到搜尋點", key="map_back", on_click=map_action, args=(go_back,), width="stretch",
              disabled=off <= 15, help="地圖移回紅色搜尋點")


map_panel()


# ---------------- 結果 ----------------
def submarket_card(info: dict, mode: str) -> None:
    """顯示全雙北 250 m 微區位次市場；若附近成交量不足則降回 1 km 或提示資料限制。"""
    status = info.get("status", "insufficient")
    st.subheader("微區位市場分區（250 m）")
    if mode == "全區典型位置":
        st.caption("目前使用「全區典型位置」，微區分區以該區中心點估計；改用「地圖點選」、「路段」或「捷運站」可看更精確的街廓分區。")

    if status == "fine_250m":
        col = info["micro_color"]
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:2px 0 8px'>"
            f"<span style='background:{col};color:#fff;padding:3px 10px;border-radius:5px;font-weight:600;font-size:0.9rem'>"
            f"{info['micro_name']}</span>"
            f"<span style='font-size:0.88rem;color:#5f5e5a'>6 群次市場：<b>{info['sub6_name']}</b></span>"
            f"</div>", unsafe_allow_html=True)
        tiles = [
            ("地段區位溢價", f"{info['prem']:+.1f}%"),
            ("物件條件貢獻", f"{info['obj']:+.1f}%"),
            ("250 m 每坪月租", f"{info['rent']:,.0f} 元"),
            ("街廓成交／套房", f"{info['n']:,} 筆（{info['studio']:.0f}%）"),
        ]
        html = "".join(
            f"<div style='background:rgba(127,127,127,0.08);border-radius:6px;padding:7px 9px'>"
            f"<div style='font-size:0.75rem;color:#888780'>{k}</div><div style='font-weight:600'>{v}</div></div>"
            for k, v in tiles)
        st.markdown(f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:6px'>{html}</div>",
                    unsafe_allow_html=True)
        extra = f"同行政區內共橫跨 {info['district_zones']} 種微區分級。" if info.get("district_zones", 1) >= 2 else ""
        st.caption(f"代表路段：{info['roads']}。{extra}（地圖上的半透明彩色方格即為周邊 250 m 微區分區，可於右上角圖層開關。）")
    elif status == "coarse_1km":
        col = info["micro_color"]
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:4px 0 6px'>"
            f"<span style='background:{col};color:#fff;padding:2px 8px;border-radius:5px;font-weight:600;font-size:0.85rem'>"
            f"{info['sub6_name']}（1 km 次市場）</span>"
            f"<span style='font-size:0.85rem;color:#5f5e5a'>區位溢價 <b>{info['prem']:+.1f}%</b>｜"
            f"每坪 {info['rent']:,.0f} 元（{info['n']:,} 筆）</span></div>", unsafe_allow_html=True)
        near_note = (f"最近的 250 m 高解析度微區位於約 **{info['nearest_m']:,} m** 外的「{info['nearest_name']}」（{info['nearest_roads']}）。"
                     if info.get("nearest_m") is not None else "")
        st.info(
            f"**此 250 m 街廓成交少於 10 筆，已自動改以 1 km 次市場呈現。** {near_note}\n\n"
            f"限制說明：實價登錄租賃資料以透過仲介或包租代管成交為主（未含房東自租），為避免樣本過少導致區位溢價波動，"
            f"系統僅對成交達門檻的 250 m 街廓顯示微區分級。",
            icon="ℹ️",
        )
    else:
        near_note = (f"最近的可分析微區距離約 **{info['nearest_m']:,} m**（{info['nearest_dist']}「{info['nearest_name']}」）。"
                     if info.get("nearest_m") is not None else "")
        st.warning(
            f"**此處附近成交量少於可分析門檻，暫無法劃分微區位次市場**（250 m 需 ≥ 10 筆、1 km 需 ≥ 30 筆有效成交）。{near_note}\n\n"
            f"**我們的資料限制：**\n"
            f"- **資料來源限制**：實價登錄以仲介或包租代管案件為主，未涵蓋房東自租市場。\n"
            f"- **地理分布限制**：雙北約 78% 土地為山區、河川、公園或非住宅用地，租屋成交原本就極少。\n"
            f"- **統計穩定度門檻**：為避免僅憑少數個案造成分區失真，低成交網格不強制分群；上方模型估價仍可參考，建議對照鄰近熱鬧路段行情。",
            icon="⚠️",
        )


def life_card(life: dict) -> None:
    kind = life["kind"]
    if kind == "district":
        st.markdown("**生活機能**　<span style='color:#854F0B'>行政區概估</span>", unsafe_allow_html=True)
        st.caption("典型位置無法代表整區的生活機能，因此不顯示店數與距離。請改用「地圖點選」或「路段」。")
        return
    fmt = lambda v: f"{v:,.0f} m" if v < 3000 else "3 km 以上"  # noqa: E731
    if kind == "road":
        head = f"沿線優於 {life['pct'][0]}–{life['pct'][1]}% 的雙北物件"
        dist = {k: f"{fmt(life[k][0])}–{fmt(life[k][1])}" for k in ("conv", "super", "market")}
        note = f"依此路段 {life['n']:,} 筆成交物件的沿線範圍（P10–P90）。"
        dl = "沿線"
    else:
        head = f"優於 {life['pct']}% 的雙北物件"
        dist = {k: fmt(life[k]) for k in ("conv", "super", "market")}
        note = "以捷運站位置估計。" if life.get("by_station") else "以搜尋點周邊 500 m 計算。"
        dl = "最近"
    st.markdown(f"**生活機能**　<span style='color:#3B6D11'>{head}</span>", unsafe_allow_html=True)
    cells = [("餐飲", life["food"]), ("便利商店", f"{dl} {dist['conv']}"), ("超市", f"{dl} {dist['super']}"),
             ("傳統市場", f"{dl} {dist['market']}"), ("藥局", life["pharm"]), ("銀行", life["bank"])]
    html = "".join(
        f"<div style='background:rgba(127,127,127,0.08);border-radius:6px;padding:6px 8px'>"
        f"<div style='font-size:0.75rem;color:#888780'>{n}</div><div style='font-weight:600'>{v}</div></div>"
        for n, v in cells)
    st.markdown(f"<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:6px'>{html}</div>",
                unsafe_allow_html=True)
    st.caption(note + " 餐飲（熱鬧／普通／較少）與藥局、銀行（充足／普通／較少）依雙北物件百分位分級：≥ 70%、30–70%、< 30%。")


left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("合理租金")
    m1, m2, m3 = st.columns(3)
    m1.metric("模型估計（元／月）", f"{res.predicted:,.0f}")
    m2.metric("合理下限（元／月）", f"{res.low:,.0f}")
    m3.metric("合理上限（元／月）", f"{res.high:,.0f}")
    cov = tm.get("coverage", 0.80)
    st.caption(f"合理區間：條件與區位相近的物件中，約 80% 的成交租金落在這個範圍（2026Q3 測試集實際覆蓋 {cov:.1%}）。")

    if res.verdict:
        color, desc = VERDICT_STYLE[res.verdict]
        st.markdown(
            f"<div style='border-left:6px solid {color};padding:0.6rem 1rem;margin:0.6rem 0;"
            f"background:rgba(127,127,127,0.06);border-radius:4px'>"
            f"<div style='font-size:1.6rem;font-weight:700;color:{color}'>{res.verdict}</div>"
            f"<div>開價 NT$ {asking:,.0f}，{desc}；比模型估計{'高' if res.gap > 0 else '低'} "
            f"{abs(res.gap):.0%}。</div></div>", unsafe_allow_html=True)
        lo, hi = min(res.low, asking) * 0.85, max(res.high, asking) * 1.15
        pos = lambda v: (v - lo) / (hi - lo) * 100  # noqa: E731
        st.markdown(
            f"""<div style='position:relative;height:46px;margin:0.4rem 0 1.2rem'>
            <div style='position:absolute;top:18px;left:0;right:0;height:6px;background:#e4e3df;border-radius:3px'></div>
            <div style='position:absolute;top:14px;left:{pos(res.low):.1f}%;width:{pos(res.high) - pos(res.low):.1f}%;
                 height:14px;background:#a3a29c;border-radius:7px'></div>
            <div style='position:absolute;top:8px;left:calc({pos(asking):.1f}% - 2px);width:4px;height:26px;
                 background:{color};border-radius:2px'></div>
            <div style='position:absolute;top:34px;left:{pos(res.low):.1f}%;transform:translateX(-50%);font-size:0.75rem'>{res.low:,.0f}</div>
            <div style='position:absolute;top:34px;left:{pos(res.high):.1f}%;transform:translateX(-50%);font-size:0.75rem'>{res.high:,.0f}</div>
            <div style='position:absolute;top:-10px;left:{pos(asking):.1f}%;transform:translateX(-50%);font-size:0.75rem;color:{color};font-weight:700'>開價</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.info("在側欄「租約」輸入開價，就能判斷偏貴、合理或划算。")

    st.subheader("為什麼是這個價格？")
    st.caption("各條件（含交通、醫療、學區與生活機能空間因子）讓這間房的每坪月租，比平均物件高或低多少（SHAP 解釋，前 8 項）。"
               "<span style='color:#eb6834'>■ 橘色＝推高租金</span>　<span style='color:#2a78d6'>■ 藍色＝壓低租金</span>",
               unsafe_allow_html=True)
    contrib = res.contributions.head(8)
    if service.startswith("一般"):  # 一般物件時，這一項其實是「不是社宅」讓租金較高，避免誤讀成社宅推高租金
        contrib = contrib.rename(index={"社宅包租代管": "一般出租（非社宅）"})
    chart = pd.DataFrame({"條件": contrib.index, "影響": (contrib.values * 100).round(1)})
    chart["方向"] = chart["影響"].map(lambda v: "推高租金" if v >= 0 else "壓低租金")
    chart["標籤"] = chart["影響"].map("{:+.1f}%".format)
    order = chart["條件"].tolist()
    # 長條外側留空間給數字標籤，窄螢幕才不會被切掉或壓到長條
    lo_v, hi_v = min(0.0, chart["影響"].min()), max(0.0, chart["影響"].max())
    pad = (hi_v - lo_v) * 0.3 + 1
    bars = alt.Chart(chart).mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("影響:Q", title="對每坪月租的影響（%）",
                scale=alt.Scale(domain=[lo_v - pad if lo_v < 0 else 0, hi_v + pad if hi_v > 0 else 0], nice=False)),
        y=alt.Y("條件:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
        color=alt.Color("方向:N", scale=alt.Scale(domain=["推高租金", "壓低租金"],
                                                range=["#eb6834", "#2a78d6"]),
                        legend=None),  # 圖例放在說明文字，窄螢幕不會被切掉或壓到長條
        tooltip=["條件", "標籤"])
    # 正值標籤放長條右端外側、負值放左端外側
    text_pos = bars.transform_filter("datum['影響'] >= 0").mark_text(align="left", dx=4).encode(
        text="標籤", color=alt.value("#52514e"))
    text_neg = bars.transform_filter("datum['影響'] < 0").mark_text(align="right", dx=-4).encode(
        text="標籤", color=alt.value("#52514e"))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#a3a29c").encode(x="x:Q")
    st.altair_chart((bars + text_pos + text_neg + rule).properties(height=300), width="stretch")

    sub_info = rc.submarket_info(res.location["x_3826"], res.location["y_3826"], city + district)
    submarket_card(sub_info, mode)

with right:
    market = rc.market_type(city + district)
    nb = res.nearby
    st.subheader("微區位與周邊機能")
    mrt_dist = ("搜尋點就在捷運站" if nb["mrt_walk_m"] < 30
                else f"步行約 **{nb['mrt_walk_m']:,} m**")
    st.markdown(f"**定位點：** {nb['location_label']}　｜　**市場類型：** {market or '樣本不足，未分群'}")
    st.markdown(
        f"- **最近捷運：** {nb['mrt_name']}（{nb['mrt_lines']}），{mrt_dist}\n"
        f"- **最近高鐵：** 高鐵{nb['hsr_name']}站，直線約 **{nb['hsr_dist_km']} km**\n"
        f"- **最近教學醫院：** {nb['hosp_name']}（{nb['hosp_level']}），距離約 **{nb['hosp_dist_m']:,} m**\n"
        f"- **最近額滿學區：** {nb['elem_name']}（步行 {nb['elem_walk_m']:,} m）、"
        f"{nb['jh_name']}（步行 {nb['jh_walk_m']:,} m{'，✅ 學區範圍內' if nb['in_top_jh_zone'] else ''}）\n"
        f"- **最近大學：** {nb['univ_name']}（步行 {nb['univ_walk_m']:,} m）"
    )
    life_card(res.life)

    st.subheader("近一年相似成交")
    comps, stats = rc.comparables(x)
    if stats["筆數"]:
        st.markdown(f"同區、同出租型態、坪數 ±30% 的成交共 **{stats['筆數']:,} 筆**，"
                    f"月租中位數 **NT$ {stats['月租中位數']:,.0f}**"
                    f"（中間一半落在 {stats['P25']:,.0f}–{stats['P75']:,.0f}）。")
        show = comps.rename(columns={"土地位置建物門牌": "門牌", "租賃日期": "日期"}).copy()
        show["門牌"] = show["門牌"].str.replace(city + district, "", regex=False)
        show["附傢俱"] = show["附傢俱"].map({1: "有", 0: "無"})
        show = show[["日期", "月租金", "坪數", "屋齡", "樓層", "附傢俱", "門牌"]]
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"月租金": st.column_config.NumberColumn(format="%d"),
                                    "坪數": st.column_config.NumberColumn(format="%.1f"),
                                    "屋齡": st.column_config.NumberColumn(format="%.0f"),
                                    "樓層": st.column_config.NumberColumn(format="%d")})
    else:
        st.write("近一年沒有條件相近的成交紀錄，模型估計的不確定性較高。")

with st.expander("使用限制"):
    st.markdown(
        "- 實價登錄只涵蓋經仲介或租賃住宅業者成交的案件，房東自租不必申報，因此行情偏向有業者經手的物件。\n"
        f"- 本工具採用 **Model B ＋ 生活機能 XGBoost**（83 特徵），2026Q3 測試集平均誤差（MAPE）{tm.get('mape', 0):.1%}、"
        f"R² {tm.get('r2', 0):.3f}；原始基準模型為 13.0%。\n"
        "- 生活機能資料來自 OpenStreetMap（社群編輯的開放地圖），連鎖店收錄較完整，小吃攤、巷弄小店可能缺漏；"
        "已剔除蝦皮店到店與校內合作社等非一般便利商店。\n"
        "- 「全區典型位置」只是行政區的代表點，生活機能與交通距離僅供概估；「路段」以整條路沿線物件統計。\n"
        "- 地圖圖層只影響顯示，不影響估價；拖曳地圖後要按「在這裡估價」才會以新位置重新計算。\n"
        "- 仍未納入室內裝潢新舊、採光通風、景觀等實價登錄中未記載的屋況條件。\n"
        "- 結果僅供看房比價參考，不構成任何租賃建議。")
