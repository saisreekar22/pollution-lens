import gradio as gr
import pandas as pd
import lightgbm as lgb
import numpy as np
import json
import os
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import folium
from folium.plugins import HeatMap
import time
from sklearn.neighbors import BallTree
import osmnx as ox
import requests

def fetch_station_data(lat, lon):
    """
    Fetches real-time air quality data from the nearest government station via WAQI API.
    Returns: (pm25_value, station_lat, station_lon, station_name)
    """
    try:
        # Use provided token or fallback to demo
        token = os.getenv("WAQI_TOKEN", "demo")
        url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token={token}"
        r = requests.get(url, timeout=5)
        data = r.json()
        
        if data.get("status") == "ok":
            iaqi = data.get("data", {}).get("iaqi", {})
            pm25_aqi = iaqi.get("pm25", {}).get("v")
            
            station_data = data.get("data", {}).get("city", {})
            name = station_data.get("name", "Unknown Station")
            geo = station_data.get("geo", [])
            
            w_lat, w_lon = None, None
            if geo and len(geo) >= 2:
                w_lat, w_lon = float(geo[0]), float(geo[1])

            if pm25_aqi is not None:
                return float(pm25_aqi), w_lat, w_lon, name
    except Exception as e:
        print(f"WAQI API Error: {e}")
    return None, None, None, None

def get_live_data(lat, lon):
    """
    Aggregates weather and air quality data from Open-Meteo and WAQI.
    Prioritizes direct sensor data from WAQI when available.
    """
    try:
        # Weather Data
        url_weather = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        r_w = requests.get(url_weather, timeout=5)
        data_w = r_w.json()
        ws = data_w["current_weather"]["windspeed"]
        wd = data_w["current_weather"]["winddirection"]
        elev = data_w.get("elevation", 10.0)

        # Global Air Quality Baseline
        global_pm25 = None
        waqi_meta = None
        
        # Primary Source: Government Sensors (WAQI)
        val, w_lat, w_lon, w_name = fetch_station_data(lat, lon)
        
        if val is not None:
            global_pm25 = val
            waqi_meta = {"lat": w_lat, "lon": w_lon, "name": w_name, "val": val}
        else:
            # Fallback Source: CAMS/Global Model via Open-Meteo
            url_aq = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm2_5"
            r_aq = requests.get(url_aq, timeout=5)
            data_aq = r_aq.json()
            global_pm25 = data_aq.get("current", {}).get("pm2_5", 25.0)

        return ws, wd, elev, global_pm25, waqi_meta
    except Exception as e:
        print(f"Data fetch failed: {e}")
        return 3.0, 180.0, 10.0, 25.0, None

# Global Resources
_MODELS = None
_STATIC_DATA = None
_SENSOR_SNAPSHOT = None
_GEOLOCATOR = None
_STATIC_TREE = None

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_assets():
    """Lazy loads heavy assets (models, static features) on first request."""
    global _MODELS, _STATIC_DATA, _SENSOR_SNAPSHOT, _GEOLOCATOR, _STATIC_TREE
    if _MODELS is not None: return
    
    # Load Static Features (Grid)
    try:
        _STATIC_DATA = pd.read_parquet(os.path.join(DATA_DIR, "static_features_1km.parquet"))
        _STATIC_TREE = BallTree(np.deg2rad(_STATIC_DATA[["lat", "lon"]].values), metric="haversine")
    except:
        _STATIC_DATA = pd.DataFrame([{"lat": 37.8, "lon": -122.3, "satellite_pm25": 25.0}])
        _STATIC_TREE = None

    # Load Sensor Snapshot (PurpleAir/Crowdsourced)
    try:
        snapshot_path = os.path.join(DATA_DIR, "purpleair_snapshot_latest.json")
        if not os.path.exists(snapshot_path):
             files = [f for f in os.listdir(DATA_DIR) if f.startswith("purpleair_snapshot_") and f.endswith(".json")]
             snapshot_path = os.path.join(DATA_DIR, sorted(files)[-1]) if files else "missing"
        
        if os.path.exists(snapshot_path):
            with open(snapshot_path, "r") as f: _SENSOR_SNAPSHOT = json.load(f)
        else:
            _SENSOR_SNAPSHOT = {"results": []}
    except: _SENSOR_SNAPSHOT = {"results": []}

    # Load LightGBM Models
    try:
        _MODELS = {
            "lower": lgb.Booster(model_file=os.path.join(MODELS_DIR, "lgbm_quantile_0.05.txt")),
            "median": lgb.Booster(model_file=os.path.join(MODELS_DIR, "lgbm_quantile_0.50.txt")),
            "upper": lgb.Booster(model_file=os.path.join(MODELS_DIR, "lgbm_quantile_0.95.txt"))
        }
    except:
        _MODELS = None
        
    from geopy.geocoders import ArcGIS
    _GEOLOCATOR = ArcGIS()

def compute_features(lat, lon, wind_speed=3.0, wind_dir=180.0, elevation=10.0, global_pm25=25.0, waqi_meta=None):
    """
    Generates the feature vector for inference by combining:
    1. Nearest sensor data (from snapshot + live WAQI injection)
    2. Static grid features (KDTree lookup)
    3. Live OSMnx features (Roads)
    4. Physics parameters (Wind vectors, Elevation)
    """
    nearest_sensors = []
    results = _SENSOR_SNAPSHOT.get("results", [])
    
    # Filter valid snapshot sensors
    valid = []
    for s in results:
        try:
            if s.get("PM2_5Value") is None: continue
            valid.append({
                "lat": float(s["Lat"]), "lon": float(s["Lon"]), 
                "pm25": float(s["PM2_5Value"]), "id": s.get("ID")
            })
        except: continue
            
    if valid:
        valid.sort(key=lambda s: (s["lat"]-lat)**2 + (s["lon"]-lon)**2)
        top_candidates = valid[:20]
        for s in top_candidates:
            s["dist"] = geodesic((lat, lon), (s["lat"], s["lon"])).meters
        top_candidates.sort(key=lambda s: s["dist"])
        nearest_sensors = top_candidates
        
    # Inject Live WAQI Station as a High-Trust Sensor
    if waqi_meta:
        w_dist = geodesic((lat, lon), (waqi_meta["lat"], waqi_meta["lon"])).meters
        waqi_sensor = {
            "lat": waqi_meta["lat"], 
            "lon": waqi_meta["lon"], 
            "pm25": waqi_meta["val"], 
            "id": f"WAQI: {waqi_meta['name']}",
            "dist": w_dist,
            "is_waqi": True 
        }
        nearest_sensors.append(waqi_sensor)
        nearest_sensors.sort(key=lambda s: s["dist"])

    # Static Features via KDTree
    satellite_pm25 = global_pm25
    static_row = {}
    used_static = False
    if _STATIC_TREE and _STATIC_DATA is not None:
        dist_rad, idx = _STATIC_TREE.query([[np.deg2rad(lat), np.deg2rad(lon)]], k=1)
        dist_km = dist_rad[0][0] * 6371
        
        if dist_km < 2.0:
            static_row = _STATIC_DATA.iloc[idx[0][0]]
            satellite_pm25 = static_row.get("satellite_pm25", global_pm25)
            used_static = True

    # Live OSM Features (Road Proximity)
    try:
        ox.settings.use_cache = True
        ox.settings.log_console = False
        ox.settings.requests_timeout = 5
        
        tags = {'highway': ['motorway', 'trunk', 'primary', 'secondary']}
        gdf = ox.features_from_point((lat, lon), tags=tags, dist=300)
        
        if not gdf.empty:
            dist_highway = 200 
            road_density = len(gdf)
        else:
             dist_highway = 2000
             road_density = 0
             
    except Exception as e:
        dist_highway = 1000
        road_density = 10

    # Physics Features
    bearing_to_highway = 270 
    angle_diff = (wind_dir - bearing_to_highway + 180) % 360 - 180
    wind_toward = wind_speed * np.cos(np.radians(angle_diff))
    
    # Feature Vector Construction
    features = [
        satellite_pm25, 
        nearest_sensors[0]["dist"] if nearest_sensors else 10000,
        nearest_sensors[0]["pm25"] if nearest_sensors else satellite_pm25,
        sum(1 for s in nearest_sensors if s["dist"] < 500) if nearest_sensors else 0,
        sum(1 for s in nearest_sensors if s["dist"] < 1000) if nearest_sensors else 0,
        dist_highway, 
        road_density, 
        static_row.get("industrial_zone_within_1km", 0) if used_static else 0,
        elevation, 
        wind_speed, wind_dir,
        1000, # Pop density
        2000, # Coast
        0 # Green space
    ]
    
    # Model Input Vector (Matched to Training)
    final_vector = [
        satellite_pm25,
        dist_highway,
        road_density,
        0, # Ind
        elevation, # Elev
        wind_speed,
        wind_dir,
        1000, # Pop
        2000, # Coast
        0 # Green
    ]
    
    debug_info = {
         "Using Static Grid": used_static,
         "Wind Speed": wind_speed,
         "Wind Direction": wind_dir,
         "Elevation": elevation,
         "Distance to Highway": dist_highway,
         "Road Density": road_density,
         "Nearest Sensor Dist": nearest_sensors[0]["dist"] if nearest_sensors else -1
    }
    return final_vector, nearest_sensors, debug_info


def predict_pm25(lat, lon):
    """
    Main inference pipeline:
    1. Fetches live data.
    2. Computes features.
    3. Selects best inference method (Official Station vs ML Model vs Global Baseline).
    4. Applies physics correction layer.
    """
    load_assets()
    ws, wd, elev, global_pm25, waqi_meta = get_live_data(lat, lon)
    feature_vector, nearest_sensors, debug_info = compute_features(lat, lon, wind_speed=ws, wind_dir=wd, elevation=elev, global_pm25=global_pm25, waqi_meta=waqi_meta)
    
    if _MODELS:
        try:
            # Inference Strategy Selection
            dist_nearest = nearest_sensors[0]["dist"] if nearest_sensors else 999999
            is_waqi = nearest_sensors[0].get("is_waqi", False) if nearest_sensors else False
            
            # Use Direct Station Data if reliable (Official or very close)
            # Use ML Model only if within valid training bounds (<50km from US sensor)
            # Otherwise fallback to Global Baseline
            
            if dist_nearest > 50000 or is_waqi: 
                if is_waqi:
                    median = float(nearest_sensors[0]["pm25"])
                else:
                    median = float(global_pm25)
                
                lower = median * 0.8
                upper = median * 1.2
                if not is_waqi: # wider uncertainty for satellite
                    lower = median * 0.5 
                    upper = median * 1.5
            else:
                lower = _MODELS["lower"].predict([feature_vector])[0]
                median = _MODELS["median"].predict([feature_vector])[0]
                upper = _MODELS["upper"].predict([feature_vector])[0]
            
            # Physics Correction Layer (PCL)
            # Adjusts predictions based on immediate physical dynamics (Wind, Elevation, Traffic)
            
            # 1. Dispersion
            if ws > 5: median *= (1.0 - (ws / 100.0))
            
            # 2. Traffic Emission
            dens = feature_vector[2]
            if dens > 0: median += (dens / 5.0)
            
            # 3. Inversion/Lapse Rate
            if elev > 10: median *= (1.0 - (elev / 2000.0))
            
            # Bounds Sanity Check
            low_f, up_f = 0.8, 1.2
            if is_waqi or dist_nearest <= 50000:
                lower = median * low_f
                upper = median * up_f
            
        except Exception as e:
            print(f"Prediction error: {e}")
            lower, median, upper = 15, 20, 25 
    else:
        # Graceful Fallback (No Models Loaded)
        base = 25.0
        if nearest_sensors and nearest_sensors[0]["dist"] < 2000:
            s = nearest_sensors[0]
            factor = max(0, 1 - s["dist"]/2000)
            median = s["pm25"] * factor + base * (1-factor)
        else:
            median = base
        lower, upper = median*0.8, median*1.2

    # Confidence Scoring
    dist = nearest_sensors[0]["dist"] if nearest_sensors else 99999
    is_waqi = nearest_sensors[0].get("is_waqi", False) if nearest_sensors else False
    
    if is_waqi:
        if dist < 5000: conf, color, text = "HIGH", "🟢", f"Official Station ({nearest_sensors[0].get('id').replace('WAQI: ', '')})"
        elif dist < 25000: conf, color, text = "MEDIUM", "🟡", "Regional Station Estimate"
        else: conf, color, text = "LOW", "🔴", "Remote Station > 25km"
    else:
        if dist < 500: conf, color, text = "HIGH", "🟢", "Reliable street-level data"
        elif dist < 2000: conf, color, text = "MEDIUM", "🟡", "Neighborhood estimate"
        else: conf, color, text = "LOW", "🔴", "Satellite estimate (uncertain)"
    
    # Actionable Advice Generation
    advice = []
    if median < 12: advice.append("Air is clean. Great for outdoor activities!")
    elif median < 35: advice.append("Air is acceptable. Sensitive groups should monitor symptoms.")
    else: 
        advice.append("⚠️ Unhealthy air! Wear an N95 mask if outside.")
        advice.append("🚫 Avoid busy roads.")
        
    if not advice:
        advice.append("✅ Air quality is good. Enjoy the outdoors!")
        advice.append("💡 Keep windows open for ventilation.")
        
    return {
        "val": round(median, 1), "low": round(lower, 1), "high": round(upper, 1),
        "conf": conf, "conf_c": color, "conf_t": text, "advice": advice,
        "sensors": nearest_sensors[:5],
        "color": "#4ade80" if median < 12 else "#f59e0b" if median < 35 else "#ef4444",
        "cat": "Good" if median < 12 else "Moderate" if median < 35 else "Unhealthy",
        "debug": debug_info
    }

# UI / UX Styling
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
body { 
    font-family: 'Outfit', sans-serif !important; 
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%) !important; 
    color: #e2e8f0 !important; 
    height: 100vh;
}
.gradio-container { max-width: 95% !important; margin: 0 auto; min-height: 100vh; display: flex; flex-direction: column; justify-content: center; }

#title-box { text-align: left; margin-bottom: 1rem; }
#title-box h1 { font-size: 3rem; color: #f8fafc; letter-spacing: -2px; font-weight: 800; text-shadow: 0 4px 12px rgba(0,0,0,0.5); display: inline-block; margin-right: 20px; }
#title-box p { color: #94a3b8; font-size: 1.25rem; display: inline-block; font-weight: 300; }

.result-card { 
    background: rgba(30, 41, 59, 0.7); 
    backdrop-filter: blur(12px); 
    padding: 2.5rem; 
    border-radius: 24px; 
    box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3); 
    text-align: center; 
    border: 1px solid rgba(255,255,255,0.1); 
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.metric-val { font-size: 7rem; font-weight: 800; line-height: 1; text-shadow: 0 4px 8px rgba(0,0,0,0.2); background: -webkit-linear-gradient(#f8fafc, #94a3b8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-cat { font-size: 2rem; font-weight: 700; text-transform: uppercase; letter-spacing: 2px; margin-top: 1rem; }

.conf-box { background: rgba(15, 23, 42, 0.6); padding: 1.5rem; border-radius: 12px; margin-top: 2rem; display: flex; align-items: center; justify-content: center; gap: 1rem; border: 1px solid rgba(255,255,255,0.1); }
.advice-box { background: rgba(51, 65, 85, 0.6); border-left: 6px solid #f97316; padding: 1.5rem; margin-top: 2rem; border-radius: 0 12px 12px 0; text-align: left; opacity: 0.95; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }
.debug-box { display: none !important; }

/* Large Inputs */
.gradio-textbox label { font-size: 1.5rem !important; font-weight: 700 !important; color: #cbd5e1 !important; margin-bottom: 0.5rem !important; }
.gradio-textbox textarea { font-size: 2rem !important; line-height: 1.5 !important; background: rgba(30, 41, 59, 0.5) !important; color: white !important; border: 1px solid rgba(255,255,255,0.2) !important; }
button.primary { font-size: 1.8rem !important; padding: 1.5rem !important; font-weight: 800 !important; background: linear-gradient(90deg, #3b82f6 0%, #2563eb 100%) !important; border: none !important; box-shadow: 0 4px 14px 0 rgba(0,118,255,0.39) !important; transition: transform 0.2s; }
button.primary:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(0,118,255,0.23) !important; }
"""

def create_app():
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), css=CUSTOM_CSS, title="Pollution Lens") as demo:
        with gr.Column(elem_id="title-box"):
            gr.Markdown("# 🌍 Pollution Lens")
            gr.Markdown("Hyperlocal Air Quality Intelligence")
        
        with gr.Row():
            with gr.Column(scale=3):
                loc_input = gr.Textbox(
                    label="📍 Search Location (Address, City, Zip)", 
                    placeholder="e.g. 123 Main St, New York, NY",
                    value="West Oakland, CA",
                    interactive=True
                )
            with gr.Column(scale=1):
                btn = gr.Button("Analyze Air", variant="primary", scale=1)

        with gr.Row(equal_height=True):
            with gr.Column(scale=65):
                map_out = gr.HTML(label="Interactive Map")
            
            with gr.Column(scale=35):
                res_box = gr.HTML(label="Results")
                
        def analyze(addr):
            try:
                load_assets()
                loc = _GEOLOCATOR.geocode(addr, timeout=10)
                if not loc:
                    return "<div>Location not found. Try adding city/state.</div>", ""
                
                lat, lon = loc.latitude, loc.longitude
                
            except Exception as e:
                print(f"Geocoding Error: {e}")
                return f"<div>Service Error: {e}</div>", ""
            
            r = predict_pm25(lat, lon)
            
            # HTML Output Generation
            html = f"""
            <div class="result-card" style="border-top: 8px solid {r['color']}">
                <div style="color: {r['color']};" class="metric-cat">{r['cat']}</div>
                <div class="metric-val" style="color: {r['color']}">{r['val']}</div>
                <div style="color: #cbd5e1; font-size: 1.1rem; font-weight: 500;">PM2.5 (µg/m³)</div>
                <div style="margin-top: 0.5rem; font-size: 0.9rem; color: #64748b;">
                    Range: {r['low']} - {r['high']}
                </div>
                
                <div class="conf-box">
                    <span style="font-size: 1.5rem;">{r['conf_c']}</span>
                    <div>
                        <div style="font-weight: 700; color: #f1f5f9; font-size: 1rem;">{r['conf']} CONFIDENCE</div>
                        <div style="font-size: 0.85rem; color: #94a3b8;">{r['conf_t']}</div>
                    </div>
                </div>
                
                <div class="advice-box">
                    <div style="font-weight: 800; color: #fdba74; margin-bottom: 0.8rem; font-size: 1.1rem; letter-spacing:0.5px;">💡 ACTIONABLE ADVICE</div>
                    {''.join([f'<div style="margin-bottom:0.5rem; color:#f8fafc; font-size: 1.05rem">• {a}</div>' for a in r['advice']])}
                </div>
                
                <div style="font-size: 0.85rem; opacity: 0.6; margin-top: 2rem; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 1rem; text-align: left; line-height: 1.6;">
                  <div style="font-weight:700; margin-bottom:0.5rem; text-transform:uppercase; letter-spacing:1px; color: #94a3b8;">How confidence works</div>
                  <div>🟢 <b>High</b>: Real sensors found within 500m or Official Station < 5km.</div>
                  <div>🟡 <b>Medium</b>: Regional sensors found within 2-25km.</div>
                  <div>🔴 <b>Low</b>: No local sensors. Using Satellite + Weather AI.</div>
                </div>
            </div>
            """
            
            # Interactive Map Generation
            m = folium.Map([lat, lon], zoom_start=14, tiles="CartoDB Positron")
            folium.Marker([lat, lon], popup="Target", icon=folium.Icon(color="black", icon="home")).add_to(m)
            
            for s in r["sensors"]:
                c = "green" if s['pm25']<12 else "orange" if s['pm25']<35 else "red"
                
                sid = s.get('id', 'Sensor')
                if "WAQI" in str(sid): 
                    c = "blue" 
                    icon_name = "certificate"
                else: 
                    icon_name = "cloud"
                    
                popup_txt = f"{sid}: {s['pm25']}"
                folium.Marker(
                    [s['lat'],s['lon']], 
                    popup=popup_txt, 
                    icon=folium.Icon(color=c, icon=icon_name, prefix='fa')
                ).add_to(m)
                
            return m._repr_html_(), html

        btn.click(analyze, loc_input, [map_out, res_box])
        
    return demo

if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860)
