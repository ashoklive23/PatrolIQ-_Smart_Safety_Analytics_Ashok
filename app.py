"""
PatrolIQ - Smart Safety Analytics Platform
==========================================
Multi-page Streamlit dashboard for crime analytics.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, pickle, warnings
warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PatrolIQ - Smart Safety Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")
MODELS_DIR = os.path.join(BASE, "models")

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
:root {
    --bg-primary: #0A1628;
    --bg-secondary: #132238;
    --bg-card: #1A2D47;
    --accent: #4FC3F7;
    --accent2: #7C4DFF;
    --accent3: #00E676;
    --danger: #FF5252;
    --warning: #FFD740;
    --text: #E0E0E0;
    --text-muted: #90A4AE;
}
html, body, [class*="st-"] { font-family: 'Inter', sans-serif !important; }
.main .block-container { padding: 1rem 2rem; max-width: 100%; }
header[data-testid="stHeader"] { background: rgba(10,22,40,0.95) !important; backdrop-filter: blur(10px); }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1F3C 0%, #132238 100%) !important;
    border-right: 1px solid rgba(79,195,247,0.15);
}
section[data-testid="stSidebar"] * { color: #E0E0E0 !important; }
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1A2D47, #132238);
    border: 1px solid rgba(79,195,247,0.2);
    border-radius: 16px; padding: 1.2rem; text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    transition: transform 0.3s, box-shadow 0.3s;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(79,195,247,0.15);
}
div[data-testid="stMetric"] label { color: #90A4AE !important; font-size: 0.85rem; font-weight: 500; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #4FC3F7 !important; font-size: 1.8rem; font-weight: 700; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #132238; border-radius: 12px; padding: 4px; }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; padding: 10px 20px; color: #90A4AE;
    font-weight: 500; background: transparent;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4FC3F7, #7C4DFF) !important;
    color: white !important; font-weight: 600;
}
.hero-header {
    background: linear-gradient(135deg, rgba(79,195,247,0.1), rgba(124,77,255,0.1));
    border: 1px solid rgba(79,195,247,0.2); border-radius: 20px;
    padding: 2rem; margin-bottom: 1.5rem; text-align: center;
}
.hero-header h1 { color: #FFFFFF; font-size: 2.2rem; font-weight: 800; margin-bottom: 0.3rem; }
.hero-header p { color: #90A4AE; font-size: 1.05rem; }
.section-header {
    background: linear-gradient(90deg, rgba(79,195,247,0.15), transparent);
    border-left: 4px solid #4FC3F7; padding: 0.8rem 1.2rem;
    border-radius: 0 12px 12px 0; margin: 1.5rem 0 1rem;
}
.section-header h2 { color: #FFFFFF; font-size: 1.4rem; margin: 0; }
.info-card {
    background: linear-gradient(135deg, #1A2D47, #132238);
    border: 1px solid rgba(79,195,247,0.15); border-radius: 14px;
    padding: 1.2rem; margin: 0.5rem 0;
}
div[data-testid="stExpander"] { background: #132238; border: 1px solid rgba(79,195,247,0.15); border-radius: 12px; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
.stSelectbox > div > div, .stMultiSelect > div > div { background-color: #1A2D47 !important; color: #E0E0E0 !important; border-color: rgba(79,195,247,0.3) !important; border-radius: 10px !important; }
.stSlider > div > div > div { color: #4FC3F7 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Data Loading (cached) ───────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Loading crime data...")
def load_data():
    path = os.path.join(DATA_DIR, "chicago_crimes_processed.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["Date"])
    return df

@st.cache_data(ttl=3600, show_spinner="Loading results...")
def load_results():
    res = {}
    files = {
        "geo_clusters": "geo_clustering_results.csv",
        "temp_clusters": "temporal_clustering_results.csv",
        "pca": "pca_results.csv",
        "tsne": "tsne_results.csv",
        "metrics": "clustering_metrics.csv",
        "pca_importance": "pca_feature_importance.csv",
        "pca_variance": "pca_variance.csv",
        "elbow": "elbow_results.csv",
    }
    for key, fname in files.items():
        p = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(p):
            res[key] = pd.read_csv(p)
    return res

def load_metadata():
    p = os.path.join(MODELS_DIR, "metadata.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return {}

# ─── Plot Theme ───────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(26,45,71,0.5)",
    font=dict(family="Inter", color="#E0E0E0"),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(bgcolor="rgba(19,34,56,0.8)", bordercolor="rgba(79,195,247,0.2)", borderwidth=1),
)
COLORS = ["#4FC3F7", "#7C4DFF", "#00E676", "#FF5252", "#FFD740",
          "#FF4081", "#448AFF", "#69F0AE", "#FFAB40", "#E040FB",
          "#18FFFF", "#B388FF"]

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0;'>
        <div style='font-size:3rem;'>🛡️</div>
        <h2 style='background:linear-gradient(135deg,#4FC3F7,#7C4DFF);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            font-size:1.6rem;font-weight:800;margin:0.3rem 0;'>PatrolIQ</h2>
        <p style='color:#90A4AE;font-size:0.85rem;'>Smart Safety Analytics Platform</p>
    </div>
    <hr style='border-color:rgba(79,195,247,0.15);margin:0.5rem 0 1rem;'>
    """, unsafe_allow_html=True)
    page = st.radio("📍 Navigation", [
        "🏠 Overview Dashboard",
        "🗺️ Geographic Clustering",
        "⏰ Temporal Analysis",
        "📊 Dimensionality Reduction",
        "🔬 Model Comparison",
        "📋 MLflow Experiments",
    ], label_visibility="collapsed")
    st.markdown("<hr style='border-color:rgba(79,195,247,0.15);margin:1rem 0;'>", unsafe_allow_html=True)
    st.markdown("<p style='color:#546E7A;font-size:0.75rem;text-align:center;'>© 2026 PatrolIQ Analytics</p>", unsafe_allow_html=True)

# ─── Load Data ────────────────────────────────────────────────────────────────
df = load_data()
results = load_results()
metadata = load_metadata()

if df is None:
    st.error("⚠️ Processed data not found. Run `python data_preprocessing.py` first, then `python ml_pipeline.py`.")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Overview Dashboard
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview Dashboard":
    st.markdown("""<div class='hero-header'>
        <h1>🛡️ PatrolIQ — Smart Safety Analytics</h1>
        <p>Analyzing {:,} crime records from Chicago to optimize public safety</p>
    </div>""".format(len(df)), unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📊 Total Records", f"{len(df):,}")
    c2.metric("🏷️ Crime Types", df["Primary Type"].nunique())
    c3.metric("🏢 Districts", df["District"].nunique())
    c4.metric("🚔 Arrest Rate", f"{df['Arrest'].mean()*100:.1f}%")
    c5.metric("🏠 Domestic", f"{df['Domestic'].mean()*100:.1f}%")

    st.markdown("<div class='section-header'><h2>📈 Crime Trends & Distribution</h2></div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        top_crimes = df["Primary Type"].value_counts().head(15)
        fig = px.bar(x=top_crimes.values, y=top_crimes.index, orientation="h",
                     color=top_crimes.values, color_continuous_scale=["#132238","#4FC3F7","#7C4DFF"],
                     labels={"x":"Count","y":"Crime Type"}, title="🏷️ Top 15 Crime Types")
        fig.update_layout(**PLOT_LAYOUT, showlegend=False, coloraxis_showscale=False, height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        hourly = df.groupby("Hour").size().reset_index(name="Count")
        fig = px.area(hourly, x="Hour", y="Count", title="⏰ Crimes by Hour of Day",
                      color_discrete_sequence=["#4FC3F7"])
        fig.update_layout(**PLOT_LAYOUT, height=500)
        fig.update_traces(fill="tozeroy", line=dict(width=3),
                          fillcolor="rgba(79,195,247,0.15)")
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        dow = df["Day_of_Week"].value_counts().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
        fig = px.bar(x=dow.index, y=dow.values, color=dow.values,
                     color_continuous_scale=["#132238","#00E676"],
                     labels={"x":"Day","y":"Count"}, title="📅 Crimes by Day of Week")
        fig.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        monthly = df.groupby("Month").size().reset_index(name="Count")
        fig = px.line(monthly, x="Month", y="Count", markers=True,
                      title="📆 Monthly Crime Distribution", color_discrete_sequence=["#FF4081"])
        fig.update_layout(**PLOT_LAYOUT, height=400)
        fig.update_traces(line=dict(width=3), marker=dict(size=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'><h2>🗺️ Crime Heatmap Preview</h2></div>", unsafe_allow_html=True)
    sample = df.sample(min(20000, len(df)), random_state=42)
    fig = px.density_mapbox(sample, lat="Latitude", lon="Longitude", radius=6,
                            center={"lat":41.8781,"lon":-87.6298}, zoom=10,
                            mapbox_style="carto-darkmatter", title="🔥 Crime Density Heatmap",
                            color_continuous_scale=["#132238","#4FC3F7","#FFD740","#FF5252"])
    fig.update_layout(**PLOT_LAYOUT, height=600, mapbox=dict(style="carto-darkmatter"))
    st.plotly_chart(fig, use_container_width=True)

    # Severity distribution
    st.markdown("<div class='section-header'><h2>⚠️ Crime Severity Analysis</h2></div>", unsafe_allow_html=True)
    sc1, sc2 = st.columns(2)
    with sc1:
        sev = df.groupby("Primary Type")["Crime_Severity_Score"].mean().sort_values(ascending=False).head(15)
        fig = px.bar(x=sev.values, y=sev.index, orientation="h", title="🎯 Average Severity by Crime Type",
                     color=sev.values, color_continuous_scale=["#00E676","#FFD740","#FF5252"])
        fig.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False, height=450)
        st.plotly_chart(fig, use_container_width=True)
    with sc2:
        season_crime = df.groupby("Season").size().reset_index(name="Count")
        fig = px.pie(season_crime, values="Count", names="Season", title="🌡️ Crimes by Season",
                     color_discrete_sequence=COLORS, hole=0.45)
        fig.update_layout(**PLOT_LAYOUT, height=450)
        fig.update_traces(textposition="inside", textinfo="percent+label",
                          marker=dict(line=dict(color="#0A1628", width=2)))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Geographic Clustering
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Geographic Clustering":
    st.markdown("""<div class='hero-header'>
        <h1>🗺️ Geographic Crime Hotspot Analysis</h1>
        <p>Identifying crime concentration zones using clustering algorithms</p>
    </div>""", unsafe_allow_html=True)

    if "geo_clusters" not in results:
        st.warning("Run `python ml_pipeline.py` first to generate clustering results.")
        st.stop()

    geo = results["geo_clusters"]
    algo_tab = st.tabs(["🎯 K-Means", "🔬 DBSCAN", "🌳 Hierarchical", "📊 Elbow Method"])

    for i, (algo, col_name) in enumerate([("K-Means","KMeans_Cluster"),("DBSCAN","DBSCAN_Cluster"),("Hierarchical","Hierarchical_Cluster")]):
        with algo_tab[i]:
            n_cl = geo[col_name].nunique()
            noise = (geo[col_name]==-1).sum() if -1 in geo[col_name].values else 0
            mc1,mc2,mc3 = st.columns(3)
            mc1.metric("Clusters Found", n_cl if noise==0 else n_cl-1)
            mc2.metric("Noise Points", f"{noise:,}")
            mc3.metric("Total Points", f"{len(geo):,}")

            geo[f"{col_name}_str"] = geo[col_name].astype(str)
            fig = px.scatter_mapbox(geo, lat="Latitude", lon="Longitude",
                                    color=f"{col_name}_str",
                                    center={"lat":41.8781,"lon":-87.6298}, zoom=10,
                                    mapbox_style="carto-darkmatter",
                                    title=f"🗺️ {algo} Crime Clusters",
                                    color_discrete_sequence=COLORS,
                                    opacity=0.6, hover_data=["Latitude","Longitude",col_name])
            fig.update_layout(**PLOT_LAYOUT, height=600)
            fig.update_traces(marker=dict(size=4))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"**Cluster Statistics — {algo}**")
            stats = geo.groupby(col_name).agg(Count=("Latitude","count"),
                Avg_Lat=("Latitude","mean"), Avg_Lon=("Longitude","mean")).reset_index()
            st.dataframe(stats.style.format({"Avg_Lat":"{:.4f}","Avg_Lon":"{:.4f}"}), use_container_width=True)

    with algo_tab[3]:
        if "elbow" in results:
            elbow = results["elbow"]
            fig = make_subplots(rows=1, cols=2, subplot_titles=["Elbow Curve (Inertia)","Silhouette Score vs K"])
            fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["inertia"], mode="lines+markers",
                          line=dict(color="#4FC3F7",width=3), marker=dict(size=10), name="Inertia"), row=1, col=1)
            fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["silhouette"], mode="lines+markers",
                          line=dict(color="#00E676",width=3), marker=dict(size=10), name="Silhouette"), row=1, col=2)
            fig.update_layout(**PLOT_LAYOUT, height=450, title_text="📐 Optimal K Selection")
            st.plotly_chart(fig, use_container_width=True)
            best_k = elbow.loc[elbow["silhouette"].idxmax(), "k"]
            st.success(f"✅ Optimal K = **{int(best_k)}** (highest silhouette score: **{elbow['silhouette'].max():.4f}**)")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Temporal Analysis
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⏰ Temporal Analysis":
    st.markdown("""<div class='hero-header'>
        <h1>⏰ Temporal Crime Pattern Analysis</h1>
        <p>Understanding when crimes occur to optimize patrol schedules</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 Temporal Clusters", "🔥 Heatmaps", "📈 Trend Analysis"])

    with tab1:
        if "temp_clusters" in results:
            tc = results["temp_clusters"]
            tc["Cluster"] = tc["Temporal_Cluster"].astype(str)
            fig = px.scatter_3d(tc, x="Hour", y="Day_of_Week_Num", z="Month",
                                color="Cluster", title="🎯 3D Temporal Crime Clusters",
                                color_discrete_sequence=COLORS, opacity=0.6,
                                labels={"Day_of_Week_Num":"Day of Week","Hour":"Hour","Month":"Month"})
            fig.update_layout(**PLOT_LAYOUT, height=600)
            st.plotly_chart(fig, use_container_width=True)

            cl_stats = tc.groupby("Temporal_Cluster").agg(
                Avg_Hour=("Hour","mean"), Avg_Day=("Day_of_Week_Num","mean"),
                Avg_Month=("Month","mean"), Count=("Hour","count"),
                Avg_Severity=("Crime_Severity_Score","mean")).reset_index()
            st.dataframe(cl_stats.style.format({"Avg_Hour":"{:.1f}","Avg_Day":"{:.1f}","Avg_Month":"{:.1f}","Avg_Severity":"{:.2f}"}), use_container_width=True)

    with tab2:
        hm_data = df.groupby(["Day_of_Week_Num","Hour"]).size().reset_index(name="Count")
        hm_pivot = hm_data.pivot(index="Day_of_Week_Num", columns="Hour", values="Count").fillna(0)
        day_labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fig = px.imshow(hm_pivot, labels=dict(x="Hour",y="Day",color="Crimes"),
                        x=[str(h) for h in range(24)], y=day_labels,
                        color_continuous_scale=["#0A1628","#132238","#4FC3F7","#FFD740","#FF5252"],
                        title="🔥 Crime Heatmap: Day × Hour", aspect="auto")
        fig.update_layout(**PLOT_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

        if "Season" in df.columns:
            sm = df.groupby(["Season","Hour"]).size().reset_index(name="Count")
            fig = px.line(sm, x="Hour", y="Count", color="Season",
                          title="🌡️ Hourly Crime by Season", color_discrete_sequence=COLORS, markers=True)
            fig.update_layout(**PLOT_LAYOUT, height=400)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        arr = df.groupby("Hour")["Arrest"].mean().reset_index()
        arr.columns = ["Hour","Arrest_Rate"]
        fig = px.bar(arr, x="Hour", y="Arrest_Rate", title="🚔 Arrest Rate by Hour",
                     color="Arrest_Rate", color_continuous_scale=["#FF5252","#FFD740","#00E676"])
        fig.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

        tp = df.groupby(["Primary Type","Is_Weekend"]).size().reset_index(name="Count")
        tp["Period"] = tp["Is_Weekend"].map({True:"Weekend",False:"Weekday"})
        top5 = df["Primary Type"].value_counts().head(8).index
        tp_filtered = tp[tp["Primary Type"].isin(top5)]
        fig = px.bar(tp_filtered, x="Primary Type", y="Count", color="Period",
                     barmode="group", title="📊 Weekday vs Weekend by Crime Type",
                     color_discrete_sequence=["#4FC3F7","#FF4081"])
        fig.update_layout(**PLOT_LAYOUT, height=450)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Dimensionality Reduction
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dimensionality Reduction":
    st.markdown("""<div class='hero-header'>
        <h1>📊 Dimensionality Reduction</h1>
        <p>Visualizing complex crime patterns in reduced feature space</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🔬 PCA Analysis", "🌀 t-SNE Visualization"])

    with tab1:
        if "pca_variance" in results and "pca" in results and "pca_importance" in results:
            pca_var = results["pca_variance"]
            n_pcs = len(pca_var)
            mc1,mc2,mc3 = st.columns(3)
            mc1.metric("PC1 Variance", f"{pca_var['Explained_Variance_Ratio'].iloc[0]*100:.1f}%")
            mc2.metric("PC2 Variance", f"{pca_var['Explained_Variance_Ratio'].iloc[1]*100:.1f}%")
            mc3.metric(f"Cumulative ({n_pcs} PCs)", f"{pca_var['Cumulative_Variance'].iloc[-1]*100:.1f}%")

            pc1, pc2 = st.columns(2)
            with pc1:
                fig = px.bar(pca_var, x="Component", y="Explained_Variance_Ratio",
                             title="📊 Explained Variance per Component",
                             color="Explained_Variance_Ratio",
                             color_continuous_scale=["#132238","#4FC3F7"])
                fig.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False, height=400)
                st.plotly_chart(fig, use_container_width=True)

            with pc2:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=pca_var["Component"], y=pca_var["Cumulative_Variance"],
                              mode="lines+markers", line=dict(color="#00E676",width=3),
                              marker=dict(size=12), fill="tozeroy",
                              fillcolor="rgba(0,230,118,0.1)"))
                fig.add_hline(y=0.7, line_dash="dash", line_color="#FFD740",
                              annotation_text="70% threshold")
                fig.update_layout(**PLOT_LAYOUT, height=400, title="📈 Cumulative Variance Explained")
                st.plotly_chart(fig, use_container_width=True)

            pca_df = results["pca"]
            fig = px.scatter(pca_df, x="PC1", y="PC2", opacity=0.4,
                             title="🔬 PCA — PC1 vs PC2 Projection",
                             color_discrete_sequence=["#4FC3F7"])
            fig.update_layout(**PLOT_LAYOUT, height=500)
            fig.update_traces(marker=dict(size=3))
            st.plotly_chart(fig, use_container_width=True)

            imp = results["pca_importance"]
            fig = px.imshow(imp.T, title="🎯 PCA Feature Loadings",
                            color_continuous_scale=["#FF5252","#132238","#4FC3F7"], aspect="auto")
            fig.update_layout(**PLOT_LAYOUT, height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("PCA results not found. Run `python ml_pipeline.py` first.")

    with tab2:
        if "tsne" in results:
            tsne_df = results["tsne"]
            fig = px.scatter(tsne_df, x="tSNE1", y="tSNE2", opacity=0.5,
                             title="🌀 t-SNE 2D Projection of Crime Features",
                             color_discrete_sequence=["#7C4DFF"])
            fig.update_layout(**PLOT_LAYOUT, height=600)
            fig.update_traces(marker=dict(size=3))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("t-SNE results not found. Run `python ml_pipeline.py` first.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Comparison
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Model Comparison":
    st.markdown("""<div class='hero-header'>
        <h1>🔬 Model Performance Comparison</h1>
        <p>Evaluating clustering algorithms using multiple metrics</p>
    </div>""", unsafe_allow_html=True)

    if "metrics" in results:
        met = results["metrics"]
        st.dataframe(met.style.highlight_max(subset=["silhouette_score","calinski_harabasz_score"], color="#1A4D2E")
                        .highlight_min(subset=["davies_bouldin_index"], color="#1A4D2E")
                        .format({"silhouette_score":"{:.4f}","davies_bouldin_index":"{:.4f}","calinski_harabasz_score":"{:.2f}"}),
                     use_container_width=True)

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            fig = px.bar(met, x="algorithm", y="silhouette_score", color="algorithm",
                         title="Silhouette Score (↑ better)", color_discrete_sequence=COLORS)
            fig.update_layout(**PLOT_LAYOUT, showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
        with mc2:
            fig = px.bar(met, x="algorithm", y="davies_bouldin_index", color="algorithm",
                         title="Davies-Bouldin (↓ better)", color_discrete_sequence=COLORS)
            fig.update_layout(**PLOT_LAYOUT, showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
        with mc3:
            fig = px.bar(met, x="algorithm", y="calinski_harabasz_score", color="algorithm",
                         title="Calinski-Harabasz (↑ better)", color_discrete_sequence=COLORS)
            fig.update_layout(**PLOT_LAYOUT, showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)

        valid = met[met["silhouette_score"]>0]
        if not valid.empty:
            best = valid.loc[valid["silhouette_score"].idxmax()]
            st.success(f"🏆 **Best Algorithm: {best['algorithm']}** — Silhouette: {best['silhouette_score']:.4f}, "
                       f"Davies-Bouldin: {best['davies_bouldin_index']:.4f}, Calinski-Harabasz: {best['calinski_harabasz_score']:.2f}")
    else:
        st.warning("Metrics not found. Run `python ml_pipeline.py` first.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MLflow Experiments
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 MLflow Experiments":
    st.markdown("""<div class='hero-header'>
        <h1>📋 MLflow Experiment Tracking</h1>
        <p>Organized experiment management and model versioning</p>
    </div>""", unsafe_allow_html=True)

    mlruns = os.path.join(BASE, "mlruns")
    if os.path.exists(mlruns):
        try:
            import mlflow
            mlflow.set_tracking_uri(f"file:///{mlruns.replace(os.sep, '/')}")
            experiments = mlflow.search_experiments()
            for exp in experiments:
                if exp.name == "Default":
                    continue
                st.markdown(f"### 🧪 Experiment: **{exp.name}**")
                st.markdown(f"<div class='info-card'><b>ID:</b> {exp.experiment_id} &nbsp;|&nbsp; <b>Location:</b> {exp.artifact_location}</div>", unsafe_allow_html=True)
                runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
                if not runs.empty:
                    display_cols = [c for c in runs.columns if c.startswith(("params.","metrics.","tags."))]
                    display_cols = ["run_id","start_time","status"] + display_cols
                    display_cols = [c for c in display_cols if c in runs.columns]
                    st.dataframe(runs[display_cols], use_container_width=True)
                else:
                    st.info("No runs found for this experiment.")
        except Exception as e:
            st.error(f"Error loading MLflow data: {e}")
    else:
        st.warning("MLflow directory not found. Run `python ml_pipeline.py` first to generate experiments.")

    st.markdown("""
    <div class='info-card' style='margin-top:1rem;'>
        <h4 style='color:#4FC3F7;'>💡 MLflow Integration Details</h4>
        <ul style='color:#90A4AE;'>
            <li>All clustering experiments tracked with parameters and metrics</li>
            <li>Dimensionality reduction results logged with variance explained</li>
            <li>Model artifacts stored for reproducibility</li>
            <li>Run <code>mlflow ui --backend-store-uri ./mlruns</code> for full MLflow UI</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
