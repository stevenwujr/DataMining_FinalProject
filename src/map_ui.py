"""app.py 用的 folium 地圖元件：可收合圖層選單、畫面中心灰色圖釘、範圍切換（皆在瀏覽器端執行，不觸發重算）。"""
from __future__ import annotations

import json

import folium
from branca.element import MacroElement
from jinja2 import Template

# (圖層代號, 名稱, 顏色, 預設顯示)
LAYERS = [
    ("submarket", "微區分區（250 m）", "#2563eb", True),
    ("food", "餐飲", "#D85A30", True),
    ("conv", "便利商店", "#378ADD", True),
    ("super", "超市／市場", "#639922", True),
    ("pharm", "藥局", "#D4537E", False),
    ("bank", "銀行", "#7F77DD", False),
    ("mrt", "捷運站", "#185FA5", True),
]
LAYER_OF = {"food": "food", "conv": "conv", "super": "super", "market": "super",
            "pharm": "pharm", "bank": "bank"}
COLOR = {k: c for k, _, c, _ in LAYERS}
SEARCH_RED = "#E24B4A"

CSS = """
.hide-submarket .lyr-submarket,.hide-food .poi-food,.hide-conv .poi-conv,.hide-super .poi-super,
.hide-pharm .poi-pharm,.hide-bank .poi-bank,.hide-mrt .lyr-mrt{display:none}
.r300 .d500,.r300 .rad-500{display:none}
.leaflet-container:not(.r300) .rad-300{display:none}
.lyr{background:#fff;border:1px solid #c9c8c2;border-radius:8px;font:12px/1.4 sans-serif;color:#2c2c2a;
 min-width:150px;box-shadow:0 1px 4px rgba(0,0,0,.12);user-select:none}
.lyr.mini{min-width:0}
.lyr .hd{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 9px;cursor:pointer}
.lyr .hd:hover{background:#f1efe8}
.lyr .sec{border-top:1px solid #ebeae5}
.lyr .bd{padding:2px 9px 7px}
.lyr label{display:flex;align-items:center;gap:6px;margin:2px 0;cursor:pointer}
.lyr .dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.lyr .rb{display:flex;gap:4px}
.lyr .rb button{flex:1;border:1px solid #c9c8c2;background:#fff;border-radius:6px;padding:2px 0;cursor:pointer;font-size:11.5px}
.lyr .rb button.on{background:#191919;color:#fff;border-color:#191919}
.lyr .note{padding:5px 9px;color:#888780;font-size:10.5px}
.lyr .chev{color:#888780;transition:transform .15s}
.lyr .closed .chev{transform:rotate(-90deg)}
.cpin{position:absolute;left:50%;top:50%;width:26px;height:36px;margin:-36px 0 0 -13px;z-index:650;
 pointer-events:none;display:none}
.wheel-hint{position:absolute;left:50%;bottom:28px;transform:translateX(-50%);z-index:700;pointer-events:none;
 background:rgba(25,25,25,.78);color:#fff;font:12px/1 sans-serif;padding:7px 11px;border-radius:6px;opacity:0;transition:opacity .2s}
.mrt-ic{background:#378ADD;color:#fff;border-radius:4px;font:bold 10px/16px sans-serif;text-align:center}
"""

_TEMPLATE = Template("""
{% macro script(this, kwargs) %}
(function(){
var map = {{ this._parent.get_name() }};
var box = map.getContainer();
if(!document.getElementById('rent-ui-style')){
  var s=document.createElement('style');s.id='rent-ui-style';s.textContent={{ this.css }};document.head.appendChild(s);}
var search = L.latLng({{ this.lat }}, {{ this.lon }});
var LAYERS = {{ this.layers }};
var st = {open:true, L:true, R:false, r:500, hide:{{ this.hidden }}};
try{var sv=JSON.parse(window.localStorage.getItem('rentLayerUI')||'null'); if(sv){st=Object.assign(st,sv);}}catch(e){}
var narrow = box.clientWidth < 560, savedOpen = st.open;
if(narrow){ st.open=false; }  // 手機等窄畫面：選單一律先收合，避免蓋住地圖
function save(){var o=Object.assign({},st); if(narrow)o.open=savedOpen;  // 窄畫面的收合不覆蓋桌機設定
  try{window.localStorage.setItem('rentLayerUI',JSON.stringify(o));}catch(e){}}
var cc = L.circle(map.getCenter(),{radius:st.r,color:'#888780',weight:1.2,dashArray:'4 4',fill:false,interactive:false});
function apply(){
  LAYERS.forEach(function(l){ box.classList.toggle('hide-'+l[0], !!st.hide[l[0]]); });
  box.classList.toggle('r300', st.r==300); cc.setRadius(st.r);
}
var ctl = L.control({position:'topright'});
function render(){
  var d = ctl._d, n = LAYERS.filter(function(l){return !st.hide[l[0]];}).length;
  d.classList.toggle('mini', !st.open);  // 不可覆寫 className，否則會洗掉 leaflet-control（失去點擊）
  if(!st.open){
    d.innerHTML='<div class="hd" data-a="open"><span>&#9776; 圖層</span><span class="chev" style="transform:rotate(-90deg)">&#9662;</span></div>'; return; }
  var h='<div class="hd" data-a="open"><b style="font-weight:600">&#9776; 圖層與範圍</b><span class="chev">&#9662;</span></div>';
  h+='<div class="sec'+(st.L?'':' closed')+'"><div class="hd" data-a="L"><span>顯示圖層（'+n+'/'+LAYERS.length+'）</span><span class="chev">&#9662;</span></div>';
  if(st.L){ h+='<div class="bd">'; LAYERS.forEach(function(l){
    h+='<label><input type="checkbox" data-k="'+l[0]+'"'+(st.hide[l[0]]?'':' checked')+'><span class="dot" style="background:'+l[2]+'"></span>'+l[1]+'</label>'; });
    h+='</div>'; }
  h+='</div><div class="sec'+(st.R?'':' closed')+'"><div class="hd" data-a="R"><span>範圍：'+st.r+' m</span><span class="chev">&#9662;</span></div>';
  if(st.R){ h+='<div class="bd"><div class="rb"><button data-r="300" class="'+(st.r==300?'on':'')+'">300 m</button><button data-r="500" class="'+(st.r==500?'on':'')+'">500 m</button></div></div>'; }
  h+='</div><div class="sec note">僅影響地圖顯示，不影響估價</div>';
  d.innerHTML=h;
}
ctl.onAdd = function(){
  var d = L.DomUtil.create('div','lyr'); this._d = d;
  L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d);
  d.addEventListener('click', function(e){
    var a=e.target.closest('[data-a]'), b=e.target.closest('[data-r]');
    if(a){ var k=a.getAttribute('data-a'); if(k=='open')st.open=!st.open; if(k=='L')st.L=!st.L; if(k=='R')st.R=!st.R; }
    else if(b){ st.r=+b.getAttribute('data-r'); apply(); }
    else return;
    save(); render();
  });
  d.addEventListener('change', function(e){
    var k=e.target.getAttribute('data-k'); if(!k) return;
    st.hide[k]=!e.target.checked; save(); apply(); render();
  });
  render(); return d;
};
ctl.addTo(map);
var pin = L.DomUtil.create('div','cpin', box);
pin.innerHTML='<svg viewBox="0 0 26 36" width="26" height="36"><path d="M13 35 C13 35 2 20 2 12 A11 11 0 1 1 24 12 C24 20 13 35 13 35Z" fill="#888780" stroke="#fff" stroke-width="2"/><circle cx="13" cy="12" r="4" fill="#fff"/></svg>';
function onMove(){
  var c = map.getCenter(); cc.setLatLng(c);
  var far = c.distanceTo(search) > 15;
  pin.style.display = far ? 'block' : 'none';
  if(far){ if(!map.hasLayer(cc)) cc.addTo(map); } else if(map.hasLayer(cc)) { map.removeLayer(cc); }
}
map.on('move', onMove);
apply(); onMove();
// 滾輪縮放：點一下地圖才啟用，滑鼠離開地圖就關閉，避免捲動頁面時誤縮放地圖
map.scrollWheelZoom.disable();
var hint = L.DomUtil.create('div','wheel-hint', box); hint.textContent='點一下地圖後即可用滾輪縮放';
var hintT=null;
box.addEventListener('wheel', function(){
  if(map.scrollWheelZoom.enabled()) return;
  hint.style.opacity=1; clearTimeout(hintT); hintT=setTimeout(function(){hint.style.opacity=0;},1200);
}, {passive:true});
map.on('click', function(){ map.scrollWheelZoom.enable(); hint.style.opacity=0; });
map.on('mouseout', function(){ map.scrollWheelZoom.disable(); });
})();
{% endmacro %}
""")


class MapUI(MacroElement):
    """加在 folium.Map 上：右上角可收合圖層選單、畫面中心灰色圖釘與範圍圈。"""

    _template = _TEMPLATE

    def __init__(self, lat: float, lon: float) -> None:
        super().__init__()
        self._name = "MapUI"
        self.lat, self.lon = lat, lon
        self.css = json.dumps(CSS)
        self.layers = json.dumps([[k, n, c] for k, n, c, _ in LAYERS], ensure_ascii=False)
        self.hidden = json.dumps({k: (not on) for k, _, _, on in LAYERS})


def base_map(search: dict, mrt, road_pts=None, zoom: int = 16) -> folium.Map:
    """搜尋點（紅色圖釘＋300／500 m 圈）、捷運站、路段沿線成交點與圖層選單；每次搜尋點改變才重建。"""
    lat, lon = search["lat"], search["lon"]
    m = folium.Map(location=[lat, lon], zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
    for r in (300, 500):
        folium.Circle([lat, lon], radius=r, color=SEARCH_RED, weight=1.5, dash_array="6 4",
                      fill=True, fill_opacity=0.05, className=f"rad-{r}", interactive=False).add_to(m)
    for _, s in mrt.iterrows():
        folium.Marker([s["lat"], s["lon"]], tooltip=f"捷運{s['station_name']}站（{s['lines']}）",
                      icon=folium.DivIcon(html='<div class="mrt-ic">M</div>', icon_size=(16, 16),
                                          icon_anchor=(8, 8), class_name="lyr-mrt")).add_to(m)
    if road_pts is not None:
        for _, p in road_pts.iterrows():
            folium.CircleMarker([p["lat"], p["lon"]], radius=3, color="#2C2C2A", weight=1,
                                fill=True, fill_opacity=0.7, tooltip="沿線成交物件").add_to(m)
    folium.Marker([lat, lon], tooltip=search.get("label", "搜尋點"),
                  icon=folium.Icon(color="red", icon="home", prefix="fa")).add_to(m)
    MapUI(lat, lon).add_to(m)
    return m


def poi_layer(pois, sub_cells=None) -> folium.FeatureGroup:
    """畫面中心周邊的生活機能點位與 250 m 微區位分區網格（地圖拖曳後在伺服器端更新）。"""
    fg = folium.FeatureGroup(name="生活機能與微區分區")
    if sub_cells is not None and len(sub_cells):
        for _, c in sub_cells.iterrows():
            col = str(c["微區顏色"])
            prem = float(c["區位溢價"])
            tip = (f"{c['微區名稱']}（{c['次市場名稱']}）｜"
                   f"區位溢價 {prem:+.1f}%｜每坪 {c['每坪月租']:,.0f} 元｜"
                   f"{int(c['筆數'])} 筆｜{c['主要路段']}")
            folium.Rectangle(
                bounds=[[float(c["lat_min"]), float(c["lon_min"])],
                        [float(c["lat_max"]), float(c["lon_max"])]],
                color=col, weight=1.2, opacity=0.75,
                fill=True, fill_color=col, fill_opacity=0.24,
                className="lyr-submarket", tooltip=tip,
            ).add_to(fg)
    for _, p in pois.iterrows():
        lyr = LAYER_OF.get(p["category"], "food")
        cls = f"poi poi-{lyr}" + (" d500" if p["dist_m"] > 300 else "")
        name = p["name"] if isinstance(p["name"], str) and p["name"] else "（未命名）"
        folium.CircleMarker([p["lat"], p["lon"]], radius=4, color="#fff", weight=1, fill=True,
                            fill_color=COLOR[lyr], fill_opacity=0.9, className=cls,
                            tooltip=name).add_to(fg)
    return fg
