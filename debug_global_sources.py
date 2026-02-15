import requests
import json

def compare_data_sources():
    lat, lon = 28.6139, 77.2090 # New Delhi
    
    print(f"--- Investigating Data Sources for Delhi ({lat}, {lon}) ---")

    # 1. Open-Meteo (Default/Europe Model)
    try:
        url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm2_5"
        r = requests.get(url, timeout=5)
        print(f"\n[Open-Meteo Default] {r.json().get('current', {})}")
    except Exception as e: print(f"OM Default Error: {e}")

    # 2. Open-Meteo (CAMS Global - potentially better for Asia)
    try:
        url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm2_5&domains=cams_global"
        r = requests.get(url, timeout=5)
        print(f"\n[Open-Meteo CAMS Global] {r.json().get('current', {})}")
    except Exception as e: print(f"OM CAMS Error: {e}")

    # 3. WAQI (World Air Quality Index) - Real Government Sensors
    # Using 'demo' token which often works for high-profile cities or IP-based rate limiting
    try:
        # Search for station first
        search_url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token=demo" 
        r = requests.get(search_url, timeout=5)
        data = r.json()
        if data.get('status') == 'ok':
            aqi = data['data']['aqi']
            # WAQI returns AQI, roughly convert to PM2.5 for comparison (US AQI 150 ~= 55ug/m3, 300 ~= 250ug/m3 nonlinear)
            # Just showing raw AQI is enough to prove "High" vs "Low"
            print(f"\n[WAQI Sensor Data] Station: {data['data'].get('city', {}).get('name')}")
            print(f"AQI: {aqi}")
            print(f"Raw Data: {data['data'].get('iaqi')}")
        else:
            print(f"\n[WAQI] Error: {data.get('data')}")
    except Exception as e: print(f"WAQI Error: {e}")

if __name__ == "__main__":
    compare_data_sources()
