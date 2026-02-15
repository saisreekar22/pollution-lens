import requests
import json

def test_delhi_aqi():
    lat, lon = 28.6139, 77.2090 # New Delhi
    
    # Open-Meteo Air Quality
    url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm2_5,us_aqi"
    print(f"Fetching from: {url}")
    
    try:
        r = requests.get(url, timeout=10)
        data = r.json()
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_delhi_aqi()
