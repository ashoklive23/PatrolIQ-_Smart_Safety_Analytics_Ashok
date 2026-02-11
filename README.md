# 🛡️ PatrolIQ - Smart Safety Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.8+-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

PatrolIQ is a comprehensive urban safety intelligence platform designed to analyze massive crime datasets and optimize police resource allocation. Built using unsupervised machine learning, it identifies geographic hotspots, discovers temporal patterns, and provides actionable insights to help law enforcement make cities safer.

## 🚀 Features
- **Geographic Hotspot Clustering**: Density-based (DBSCAN) and centroid-based (K-Means) clustering of crime locations.
- **Temporal Analysis**: Identifying high-risk time slots and seasonal crime behaviors.
- **Dimensionality Reduction**: Visualizing 22+ crime variables in 2D/3D using PCA and t-SNE.
- **Experiment Tracking**: Full MLflow integration for logging model parameters and metrics.
- **Interactive Dashboard**: Premium multi-page Streamlit application for real-time visualization.
- **Containerization**: Ready-to-deploy Docker and Docker-Compose setup.

## 📊 Findings & Insights

### 1. Geographic Patterns
- **DBSCAN** proved superior for geographic clustering with a **Silhouette Score of 0.55**, successfully identifying naturally occurring high-density crime zones while filtering out isolated incidents as noise.
- Major hotspots identified in Chicago's South and West sides, allowing for surgical patrol deployment rather than broad-stroke allocation.

### 2. Temporal Trends
- **Peak Crime Hours**: Violent crimes (Battery, Assault) peak between **10 PM and 2 AM**, while property crimes show higher frequency during business hours.
- **Weekend Surge**: Domestic incidents and public peace violations see a significant **15-20% increase** during weekend nights.
- **Seasonality**: Higher crime rates are observed during **Summer months**, correlating with increased outdoor activities.

### 3. Dimensionality Reduction
- **PCA Analysis**: Successfully reduced 22+ features to 5 principal components while retaining **80.1% of the original variance**.
- **Top Drivers**: Location (Latitude/Longitude), Time of Day, and Community Area were identified as the most significant features driving crime patterns.

## 🛠️ Tech Stack
- **Languages**: Python
- **Analytics**: Pandas, NumPy, Scikit-Learn, SciPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Framework**: Streamlit
- **MLOps**: MLflow
- **Deployment**: Docker, Docker-Compose

## 📥 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ashoklive23/PatrolIQ-_Smart_Safety_Analytics_Ashok.git
   cd PatrolIQ-_Smart_Safety_Analytics_Ashok
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Place the Chicago Crime Dataset (`Crimes_-_2001_to_Present.csv`) in the root directory.

## 🏃 Usage

### 1. Preprocess the Data
```bash
python data_preprocessing.py
```

### 2. Run the ML Pipeline
```bash
python ml_pipeline.py
```

### 3. Launch the Dashboard
```bash
streamlit run app.py
```

### 4. Optional: Run with Docker
```bash
docker-compose up --build
```

## 🎯 Conclusion
PatrolIQ demonstrates the power of data-driven public safety analytics. By transitioning from reactive to proactive policing, law enforcement agencies can optimize their resources, reduce response times, and identify critical neighborhoods that require intervention. The integration of DBSCAN and PCA provides a robust framework for identifying high-risk areas with high statistical confidence.

---
**Developed by [Ashok]**
*Project for Public Safety and Urban Analytics*
