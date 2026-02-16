import requests
import os

def get_waqi_data(lat, lon):
    try:
        # distinct "demo" token allows for IP-based rate limiting, better than nothing
        token = "demo"
        url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token={token}"
        print(f"Querying WAQI: {url}")
        r = requests.get(url, timeout=5)
        data = r.json()
        
        if data.get("status") == "ok":
            iaqi = data.get("data", {}).get("iaqi", {})
            pm25_aqi = iaqi.get("pm25", {}).get("v")
            
            if pm25_aqi is not None:
                print(f"✅ WAQI found station: {data['data'].get('city', {}).get('name')} (AQI: {pm25_aqi})")
                return float(pm25_aqi)
            else:
                print("❌ WAQI found station but no PM2.5 data.")
        else:
            print(f"❌ WAQI Error Status: {data.get('status')}, Data: {data.get('data')}")
    except Exception as e:
        print(f"WAQI Exception: {e}")
    return None

if __name__ == "__main__":
    lat, lon = 28.6139, 77.2090 # Delhi
    print(f"Testing WAQI for Delhi ({lat}, {lon})...")
    val = get_waqi_data(lat, lon)
    print(f"\nFinal Result: {val}")
