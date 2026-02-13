---
title: Pollution Lens
emoji: 🌍
colorFrom: blue
colorTo: green
sdk: docker
sdk_version: 4.44.1
app_file: app.py
pinned: false
---

# 🌍 Pollution Lens

**"See your street's air quality — not your city's average"**

Pollution Lens is a hyperlocal air quality mapping system designed to provide actionable, street-level PM2.5 estimates for vulnerable populations. Unlike standard weather apps that show city-wide averages, Pollution Lens uses open data (PurpleAir sensors, satellite imagery) and physics-informed machine learning to estimate air quality at your specific location.

## Key Features
- **Street-Level Accuracy**: Estimates PM2.5 variation within neighborhoods.
- **Uncertainty Transparency**: Clearly indicates when data is "High Confidence" (near sensors) vs. "Low Confidence" (satellite estimate).
- **Actionable Advice**: Provides specific recommendations (e.g., "Walk on the north side of the street") based on wind patterns and pollution sources.
- **Privacy-First**: No user accounts, no location tracking. All processing happens ephemerally.

## Validation Metrics (Target)
- **MAE (Mean Absolute Error)**: < 10 µg/m³ (within 500m of sensors)
- **PICP (Prediction Interval Coverage)**: ~90%

## Setup & usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `python app.py`

## Data Sources
- **PurpleAir**: Real-time sensor network.
- **OpenStreetMap**: Road networks and building data.
- **OpenWeather**: Global pollution baseline (satellite).
- **NASA**: Elevation data.

## License
MIT License
