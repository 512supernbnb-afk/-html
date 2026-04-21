import pandas as pd
import geopandas as gpd
import numpy as np
import folium
import branca.colormap as cm
import json
from folium.plugins import LocateControl 
from pathlib import Path
from scipy.interpolate import griddata
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
from datetime import datetime

# =========================
# 1️⃣ 基礎設定
# =========================
BASE_DIR = Path("/Users/wang/Desktop/2026 降雨量分析")
DATA_DIR = BASE_DIR / "分析資料TaiESM1"
BOUNDARY_FILE = BASE_DIR / "里界" / "NLSC_嘉義市里界_T97_201803.shp"

CURRENT_DATE = datetime.now().strftime("%Y%m%d")
GENERATED_AT = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
OUTPUT_NAME = f"嘉義市_氣候變遷降雨風險分析圖_TaiESM1_{CURRENT_DATE}.html"
MODEL_VERSION = "TaiESM1"

SCENARIOS = ["ssp126", "ssp245", "ssp370", "ssp585"]
RAIN_LEVELS = {"大雨(≧80)": 80, "豪雨(≧200)": 200, "大豪雨(≧350)": 350, "超大豪雨(≧500)": 500}
TARGET_CRS = "EPSG:3826" 

RAIN_COLORS = {
    "大雨(≧80)":      ['#fff7bc', '#fec44f', '#d95f0e'],
    "豪雨(≧200)":     ['#fee8c8', '#fdbb84', '#e34a33'],
    "大豪雨(≧350)":   ['#fde0dd', '#fa9fb5', '#c51b8a'],
    "超大豪雨(≧500)": ['#efedf5', '#9e9ac8', '#54278f']
}

COLOR_MAPS = {k: cm.LinearColormap(v, vmin=0, vmax=100) for k, v in RAIN_COLORS.items()}
JS_GRADS = {k: f"linear-gradient(to right, {v[0]}, {v[1]}, {v[2]})" for k, v in RAIN_COLORS.items()}

# =========================
# 2️⃣ 初始化地圖與圖層
# =========================
boundary_gdf = gpd.read_file(BOUNDARY_FILE).to_crs(TARGET_CRS)
city_boundary = boundary_gdf.union_all()
city_boundary_wgs84 = gpd.GeoSeries([city_boundary], crs=TARGET_CRS).to_crs("EPSG:4326")
district_base_wgs84 = boundary_gdf[["VILLCODE", "VILLNAME", "geometry"]].rename(
    columns={"VILLCODE": "district_code", "VILLNAME": "district"}).to_crs("EPSG:4326")
district_bounds = city_boundary_wgs84.total_bounds.tolist()

m = folium.Map(location=[23.475, 120.447], zoom_start=13, tiles=None)
folium.TileLayer('OpenStreetMap', name='街道', control=False, opacity=0.8).add_to(m)
sat_layer = folium.TileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                 attr='Esri', name='衛星', control=False, show=False).add_to(m)

folium.map.CustomPane("district_top_pane", z_index=1002).add_to(m)
district_click_layer = folium.GeoJson(district_base_wgs84, name="里界互動", pane="district_top_pane",
    style_function=lambda x: {'fillColor': '#ffffff', 'fillOpacity': 0.02, 'color': '#666666', 'weight': 1.2, 'opacity': 0.5},
    highlight_function=lambda x: {'fillOpacity': 0.1, 'weight': 2.5, 'color': '#000'},
    tooltip=folium.GeoJsonTooltip(fields=['district'], aliases=['里別:']), control=False).add_to(m)

# =========================
# 3️⃣ 分析處理 (略過邏輯，保持同步)
# =========================
layer_js_meta, district_layer_stats = [], {}
for ssp in SCENARIOS:
    files = sorted(DATA_DIR.glob(f"*{ssp}*.csv"))
    if not list(files): continue
    df_all = pd.concat([pd.read_csv(f).melt(id_vars=["lon", "lat"], var_name="date", value_name="prcp") for f in files])
    for level_name, threshold in RAIN_LEVELS.items():
        prob_df = df_all.assign(is_hit=df_all["prcp"] >= threshold).groupby(["lon", "lat"])['is_hit'].mean().reset_index()
        prob_df['prob_pct'] = prob_df['is_hit'] * 100
        pts_gdf = gpd.GeoDataFrame(prob_df, geometry=gpd.points_from_xy(prob_df.lon, prob_df.lat), crs="EPSG:4326").to_crs(TARGET_CRS)
        pts_coords = np.array(pts_gdf.geometry.apply(lambda p: [p.x, p.y]).tolist())
        xmin, ymin, xmax, ymax = city_boundary.bounds
        grid_x, grid_y = np.mgrid[xmin:xmax:180j, ymin:ymax:180j] 
        grid_z = np.nan_to_num(np.clip(griddata(pts_coords, prob_df['prob_pct'].values, (grid_x, grid_y), method='cubic'), 0, 100))
        fig, ax = plt.subplots(); cntr = ax.contourf(grid_x, grid_y, grid_z, levels=28); plt.close(fig)
        polys, poly_vals = [], []
        for i, path in enumerate(cntr.get_paths()):
            for coords in path.to_polygons():
                if len(coords) < 3: continue
                p = Polygon(coords).buffer(0)
                if p.is_valid: polys.append(p); poly_vals.append(cntr.levels[i])
        gdf_poly = gpd.GeoDataFrame({'prob': poly_vals}, geometry=polys, crs=TARGET_CRS).clip(city_boundary).to_crs("EPSG:4326")
        layer_label = f"{ssp.upper()} ｜ {level_name}"
        max_v = round(float(gdf_poly["prob"].max()), 2) if not gdf_poly.empty else 0.0
        if not gdf_poly.empty:
            joined = gpd.sjoin(gdf_poly, district_base_wgs84, how="inner", predicate="intersects")
            if not joined.empty:
                ds = joined.groupby(["district"])["prob"].agg(["mean", "max"]).reset_index()
                district_layer_stats[layer_label] = { r["district"]: {"mean": round(r["mean"], 2), "max": round(r["max"], 2)} for _, r in ds.iterrows() }
        is_show = (ssp == "ssp245" and level_name == "大雨(≧80)")
        fg = folium.FeatureGroup(name=layer_label, overlay=False, show=is_show, control=False)
        folium.GeoJson(gdf_poly, style_function=lambda x, cmap=COLOR_MAPS[level_name]: {
            'fillColor': cmap(x['properties']['prob']), 'color': 'none', 'fillOpacity': 0.7
        }).add_to(fg)
        fg.add_to(m)
        layer_js_meta.append({"js_name": fg.get_name(), "label": layer_label, "max_prob": max_v})

# =========================
# 4️⃣ 高級 UI 注入 (核心修改：衛星按鈕樣式)
# =========================
LocateControl(auto_start=False, flyTo=True).add_to(m)

ui_html = f"""
<style>
    /* 高級衛星按鈕樣式 */
    #toggle-sat-btn {{
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(0, 0, 0, 0.1);
        border-radius: 10px;
        padding: 10px 16px;
        cursor: pointer;
        font-family: 'Microsoft JhengHei', sans-serif;
        font-weight: 800;
        font-size: 14px;
        color: #333;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    #toggle-sat-btn:hover {{
        background: rgba(255, 255, 255, 1);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
    }}
    #toggle-sat-btn.active {{
        background: #2c3e50;
        color: white;
        border-color: #1a252f;
        box-shadow: inset 0 2px 8px rgba(0,0,0,0.4);
    }}
</style>

<div id="sat-control-container" style="position: fixed; top: 15px; right: 15px; z-index: 9999;">
    <button id="toggle-sat-btn">
        <span id="sat-icon">🗺️</span> <span>切換衛星圖層</span>
    </button>
</div>

<div id="left-panel-container" style="position: fixed; bottom: 30px; left: 10px; width: 380px; z-index: 9999; display: flex; flex-direction: column-reverse; gap: 12px; pointer-events: none;">
    <div id="info-box" style="pointer-events: auto; background: white; border: 1px solid #ccc; padding: 18px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); font-family: 'Microsoft JhengHei', sans-serif;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px;">
            <span style="font-size: 18px; font-weight: 800; color: #333;">氣候情境說明－短期(2021-2040)</span>
            <button onclick="toggleInfo()" id="toggle-btn" style="cursor:pointer; font-size:12px; border:1px solid #ccc; background:#f9f9f9; padding: 2px 8px; border-radius:4px;">收合</button>
        </div>
        <div id="info-content">
            <div style="line-height: 1.8; font-size: 15px; color: #444;">
                <div><b>模式：</b> {MODEL_VERSION}</div>
                <div><b>情境：</b> SSP1-2.6 / 2-4.5 / 3-7.0 / 5-8.5</div>
                <div><b>目前圖層：</b> <span id="current-layer" style="color:#4a148c; font-weight:700;">--</span></div>
                <div><b>最大機率：</b> <span id="current-max-prob" style="color:#4a148c; font-size:20px; font-weight:800;">--</span><span style="font-size:14px; color:#4a148c;">%</span></div>
                <div style="font-size: 13px; color: #777; margin-top: 5px;">嘉義市韌性防災計畫－中正大學學研團隊製。</div>
            </div>
            <div style="margin-top: 15px; border: 1px solid #eee; border-radius: 8px; padding: 12px; background: #fff;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <b style="font-size:14px;">行政區風險 Top 5</b>
                    <button id="export-csv-btn" style="font-size:11px; cursor:pointer; background:#fff; border:1px solid #ccc; border-radius:4px; padding: 2px 6px;">匯出CSV</button>
                </div>
                <div id="top5-panel" style="font-size:13px; color: #555;">載入中...</div>
            </div>
            <div style="margin-top: 15px; font-size: 13px; line-height: 1.6;">
                <div style="display:flex; align-items:flex-start; margin-bottom:8px;"><span style="color:red; margin-right:8px; font-size:16px;">●</span><span><b>發生機率：</b> 指特定情境下日降雨量超過門檻值的模擬機率。</span></div>
                <div style="display:flex; align-items:flex-start; margin-bottom:8px;"><span style="color:#007bff; margin-right:8px; font-size:16px;">●</span><span><b>分析指標：</b> 整合歷史極端降雨分佈進行機率推估。</span></div>
            </div>
            <div style="font-size: 11px; color: #999; margin-top: 12px; border-top: 1px solid #eee; padding-top: 8px;">
                生成時間：{GENERATED_AT}｜資料來源：TCCIP AR6 1km 網格日資料
            </div>
        </div>
    </div>
    <div id="quick-control-box" style="pointer-events: auto; background: white; border: 1px solid #ccc; padding: 12px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); font-family: 'Microsoft JhengHei', sans-serif;">
        <div style="font-size: 13px; font-weight: 800; margin-bottom: 8px;">快速切換</div>
        <div style="display:flex; gap:8px; margin-bottom:8px;">
            <select id="scenario-select" style="flex:1; padding:6px; border-radius:4px; border:1px solid #ccc; font-size:13px;"></select>
            <select id="rain-select" style="flex:1; padding:6px; border-radius:4px; border:1px solid #ccc; font-size:13px;"></select>
        </div>
        <button id="reset-view-btn" style="width:100%; padding:8px; background:#f4f4f4; border:1px solid #ccc; border-radius:4px; font-size:13px; font-weight:bold; cursor:pointer;">重設視圖與預設圖層</button>
    </div>
</div>

<div id="prob-legend" style="position: fixed; bottom: 50px; right: 15px; width: 240px; background: white; border: 1px solid #ccc; z-index: 9999; padding: 12px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); font-family: 'Microsoft JhengHei', sans-serif;">
    <div style="font-weight: 800; font-size: 14px; margin-bottom: 6px; color: #333;">機率分佈圖例 (%)</div>
    <div id="legend-subtitle" style="font-size: 12px; color: #666; margin-bottom: 10px;">--</div>
    <div id="legend-gradient" style="height: 14px; border-radius: 4px; margin-bottom: 8px;"></div>
    <div style="display: flex; justify-content: space-between; font-size: 11px; color: #444; font-weight: bold;">
        <span>0</span><span>20</span><span>40</span><span>60</span><span>80</span><span>100</span>
    </div>
</div>

<script>
var mapObj, meta = __META__, stats = __STATS__, grads = __GRADS__, distLayer, satLayer;
var highlightLayer = null, activePopup = null;

function toggleInfo() {{ 
    var c = document.getElementById("info-content"), b = document.getElementById("toggle-btn");
    c.style.display = (c.style.display === "none") ? "block" : "none";
    b.innerText = (c.style.display === "none") ? "展開" : "收合";
}}

function focusD(n) {{ 
    if (highlightLayer) mapObj.removeLayer(highlightLayer);
    if (activePopup) mapObj.closePopup(activePopup);
    var cur = document.getElementById("current-layer").innerText;
    var dData = stats[cur] ? stats[cur][n] : null;
    distLayer.eachLayer(l => {{ 
        if(l.feature.properties.district===n){{ 
            mapObj.flyToBounds(l.getBounds(), {{ padding: [60, 60], maxZoom: 15, duration: 1.2 }}); 
            highlightLayer = L.geoJson(l.feature, {{ style: {{ color: '#e91e63', weight: 4, opacity: 0.8, fillColor: '#e91e63', fillOpacity: 0.15 }} }}).addTo(mapObj);
            activePopup = L.popup().setLatLng(l.getBounds().getCenter()).setContent(`<div style="font-family:'Microsoft JhengHei'; padding:5px;"><b>${{n}}</b><br>最大機率：<span style="color:#4a148c; font-weight:bold;">${{dData ? dData.max.toFixed(2) : '--'}}%</span></div>`).openOn(mapObj);
        }} 
    }}); 
}}

function updateUI() {{
    var active = meta.find(i => mapObj.hasLayer(window[i.js_name]));
    if(!active) return;
    document.getElementById("current-layer").innerText = active.label;
    document.getElementById("current-max-prob").innerText = active.max_prob.toFixed(2);
    var pts = active.label.split(" ｜ ");
    document.getElementById("scenario-select").value = pts[0];
    document.getElementById("rain-select").value = pts[1];
    document.getElementById("legend-subtitle").innerText = pts[1];
    document.getElementById("legend-gradient").style.background = grads[pts[1]];
    var data = stats[active.label] || {{}}, panel = document.getElementById("top5-panel");
    var rows = Object.entries(data).map(([n,v])=>({{n, ...v}})).sort((a,b)=>b.max-a.max).slice(0,5);
    panel.innerHTML = rows.map((r,i) => `<div style="cursor:pointer; border-bottom:1px dashed #eee; padding:6px 0;" onclick="focusD('${{r.n}}')" onmouseover="this.style.background='#f0f0f0'" onmouseout="this.style.background='none'">${{i+1}}. ${{r.n}} ｜ 平均 ${{r.mean.toFixed(2)}}% ｜ 最大 ${{r.max.toFixed(2)}}%</div>`).join("");
}}

function init() {{
    mapObj = window["{m.get_name()}"];
    distLayer = window["{district_click_layer.get_name()}"];
    satLayer = window["{sat_layer.get_name()}"];
    var sS = document.getElementById("scenario-select"), rS = document.getElementById("rain-select");
    sS.innerHTML = __SCENARIOS__.map(s => `<option value="${{s}}">${{s}}</option>`).join("");
    rS.innerHTML = __RAINS__.map(r => `<option value="${{r}}">${{r}}</option>`).join("");
    sS.onchange = rS.onchange = function() {{
        var target = sS.value + " ｜ " + rS.value;
        meta.forEach(i => {{ if(mapObj.hasLayer(window[i.js_name])) mapObj.removeLayer(window[i.js_name]); }});
        var found = meta.find(i => i.label === target); 
        if(found) mapObj.addLayer(window[found.js_name]);
        if (highlightLayer) mapObj.removeLayer(highlightLayer);
        updateUI();
    }};
    
    // 高級切換邏輯
    var btn = document.getElementById("toggle-sat-btn");
    btn.onclick = function() {{
        if(mapObj.hasLayer(satLayer)) {{
            mapObj.removeLayer(satLayer);
            this.classList.remove("active");
            document.getElementById("sat-icon").innerText = "🗺️";
        }} else {{
            mapObj.addLayer(satLayer);
            this.classList.add("active");
            document.getElementById("sat-icon").innerText = "🛰️";
        }}
    }};

    document.getElementById("export-csv-btn").onclick = function() {{
        var cur = document.getElementById("current-layer").innerText;
        var csv = "里別,平均機率,最大機率\\n" + Object.entries(stats[cur]).map(([n,v])=>`${{n}},${{v.mean}},${{v.max}}`).join("\\n");
        var link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob(["\\uFEFF" + csv], {{type: 'text/csv'}}));
        link.download = `嘉義市_${{cur}}.csv`; link.click();
    }};
    document.getElementById("reset-view-btn").onclick = () => {{
        var b = __BOUNDS__; mapObj.fitBounds([[b[1], b[0]], [b[3], b[2]]]);
        sS.value = "SSP245"; rS.value = "大雨(≧80)"; sS.onchange();
    }};
    updateUI();
}}
setTimeout(init, 800);
</script>
"""

# 取代變數
ui_html = ui_html.replace("__META__", json.dumps(layer_js_meta))
ui_html = ui_html.replace("__STATS__", json.dumps(district_layer_stats, ensure_ascii=False))
ui_html = ui_html.replace("__SCENARIOS__", json.dumps([s.upper() for s in SCENARIOS]))
ui_html = ui_html.replace("__RAINS__", json.dumps(list(RAIN_LEVELS.keys())))
ui_html = ui_html.replace("__BOUNDS__", json.dumps(district_bounds))
ui_html = ui_html.replace("__GRADS__", json.dumps(JS_GRADS))

m.get_root().html.add_child(folium.Element(ui_html))
m.save(str(BASE_DIR / OUTPUT_NAME))
print(f"✅ UI 已升級完成！衛星按鈕已高級化。檔名：{OUTPUT_NAME}")
