# Hacking the Invisible: Why I Built "Pollution Lens" to See What Streets Are Breathing

Air quality apps are lying to us. 

Okay, maybe not *lying*, but they are averaging the truth into irrelevance. When you check your weather app and it says "AQI 45 (Good)," that’s usually a city-wide average from a sensor miles away. It doesn't know that you're standing next to a idling diesel truck, or that your specific street is a canyon trapping exhaust fumes.

I built **Pollution Lens** because I wanted to know the truth about the air *right here*, not "somewhere in the city."

This is the story of how I built a hyperlocal, physics-informed air quality engine that combines satellite data, street-level sensors, and fluid dynamics logic to estimate PM2.5 levels at a resolution your weather app can't touch.

---

## 🌍 The Problem: The "Average" Trap

Pollution is hyper-local. PM2.5 (particulate matter smaller than 2.5 microns) behaves like a fluid. It flows around buildings, gets trapped in pockets, and dissipates with wind.

A sensor 2km away might read "Green," but if you're jogging along a 6-lane highway, you are breathing "Red." Vulnerable populations—kids with asthma, the elderly—often live in these pockets of invisible danger, blissfully unaware because the official station down the road says everything is fine.

I wanted to bridge that gap. I wanted a tool that could:
1.  **Ingest** real-time data from thousands of community sensors (PurpleAir).
2.  **Combine** it with satellite precision (OpenWeather).
3.  **Correct** it with physics (Wind, Elevation, Road Density).
4.  **Visualize** it instantly for any address on Earth.

## 🏗️ The Architecture

Pollution Lens isn't just a wrapper around an API. It's a hybrid inference engine.

### 1. The Data Pipeline (The "Eyes")
The system ingests data from three distinct layers of reality:
*   **Ground Truth:** I tap into the **PurpleAir** network, accessing thousands of real-time laser sensors. This gives me street-level granular data but has coverage gaps.
*   **The View from Above:** For areas without sensors, I fallback to **OpenWeather/Satellite** estimates, providing a global baseline.
*   **The Context:** I uses **OSMnx** to dynamically query OpenStreetMap for road networks. The system literally "looks" at the map to count road segments and highway proximity in real-time.

### 2. The Brain: LightGBM Quantile Regression
Predicting a single number is dangerous. If I tell you "25 µg/m³," you trust it. But if the nearest sensor is 10km away, I *should* be telling you "Subject to high uncertainty."

That's why I didn't just train a regressor. I trained a **Quantile Regressor** using **LightGBM**.
Instead of one prediction, the model outputs three:
*   **10th Percentile (Optimistic)**
*   **50th Percentile (Median/Most Likely)**
*   **90th Percentile (Pessimistic)**

This allows Pollution Lens to generate **Confidence Intervals**. If the gap between the 10th and 90th percentile is huge, the UI explicitly warns you: *"Low Confidence: Satellite Estimate."* If it's narrow, it says *"High Confidence: Street Level."* Transparency is a feature.

### 3. The "Secret Sauce": Physics Correction Layer
Machine Learning models are great at patterns, but sometimes they struggle with physics. A model might not fully "understand" that wind blows pollution *away* from a source.

So, I wrote a deterministic **Physics Correction Layer** that sits on top of the ML predictions. It applies fluid dynamics heuristics in real-time:
*   **Wind Dispersion:** High wind speeds (>10km/h) exponentially decay the predicted pollution levels.
*   **Street Canyon Effect:** High road density + low wind speed = penalty (pollution trapping).
*   **Lapse Rate:** Higher elevations generally mean cleaner air due to atmospheric inversion layers, so I apply a lapse rate correction based on elevation data from Open-Meteo.

This hybrid approach (ML + Physics) makes the model robust even when data is sparse.

## 🛠️ The Stack

I wanted this to be accessible, snappy, and beautiful.

*   **Frontend/Backend:** **Gradio (Python)**. I know, Gradio is usually for prototypes, but with custom CSS and the new Blocks API, I pushed it to its limit to create a premium, glassmorphic UI.
*   **Map Engineering:** **Folium**. Generating interactive leaflet maps on the fly with colored markers for sensor confidence and pollution hotspots.
*   **Deployment:** **Docker + Hugging Face Spaces**.
    *   *Challenge:* Python 3.13 dropped a critical audio module (`audioop`) that Gradio depended on.
    *   *Solution:* I built a custom Docker runtime based on Python 3.11 to ensure stability and control over the aggressive dependency chain.

## 🚀 Why This Matters

This isn't just a coding project. It's a tool for **agency**.

*   **Urban Planning:** Identifying "invisible" hotspots that average sensors miss.
*   **Real Estate:** Checking the *actual* air quality of a filtered apartment listing.
*   **Health:** Helping a jogger choose the parallel street that has 40% less particulate matter.

We optimize our lives for wifi speed and commute times. It's time we optimized for the air we breathe.

Check out the live project here: [Pollution Lens](https://huggingface.co/spaces/sreekarv22/pollution-lens)

*Built with Python, Physics, and Coffee.*

---
*Tags: #MachineLearning #Python #DataScience #CleanTech #UrbanPlanning #OpenSource*
