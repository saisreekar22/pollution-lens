Hey everyone, I built and deployed a hyperlocal air pollution tracker called Pollution Lens.

Most weather apps rely on city-wide averages or simple interpolation (IDW). This completely misses the reality of urban pollution, which gets trapped in street canyons and accumulates near heavy traffic.

To solve this, I built a hybrid inference engine that combines sparse ground-truth data (PurpleAir sensors) with global satellite estimates (OpenWeather) and local physical features.

**1. The Machine Learning Layer**
Instead of just predicting a single "average" number, I trained a Quantile Regression model using LightGBM. It takes in 10 inputs, including **Satellite PM2.5, Road Network Density, Proximity to Highways, Elevation, and Wind Vectors**.

The model predicts a *range* of possible results (confidence intervals). This is crucial because when you are far from a sensor...

**2. The Physics Correction Layer**
A raw ML model doesn't understand fluid dynamics. I implemented a custom post-processing layer that enforces physical constraints on the predictions:

*   **Wind Dispersion:** Pollution drops off exponentially as wind speed increases. I wrote a decay function that models this—basically, a stiff breeze will correctly "clear" the map in real-time.
*   **Street Canyon Effect:** Dense urban areas trap exhaust. The system downloads the actual street network from OpenStreetMap (via OSMnx) and calculates road density. If it detects a "canyon" (lots of roads + low wind), it adds a penalty to the pollution estimate.
*   **Vertical Mixing:** Inversion layers often trap pollution near the ground. The model uses elevation data to adjust for this, giving higher-altitude areas a "clean air" bonus.

**The Stack**
The app is built with Python (Pandas + Scikit-Learn), containerized with Docker to manage complex dependencies, and deployed on Hugging Face Spaces. The frontend uses Gradio for the UI and Folium for the interactive maps.

Check out the live deployment here: https://sreekarv22-pollution-lens.hf.space/

#MachineLearning #Python #CleanTech #Docker #OpenSource #DataScience
