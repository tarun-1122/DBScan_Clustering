import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# Page Configuration
st.set_page_config(page_title="DBSCAN Clustering", layout="wide")

st.title("🛍️ Mall Customer Segmentation using DBSCAN")

# Load Dataset
df = pd.read_csv("data/Mall_Customers.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Features for Clustering
features = ["Annual Income (k$)", "Spending Score (1-100)"]

X = df[features]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# DBSCAN Parameters
st.subheader("DBSCAN Parameters")

eps = st.slider(
    "Epsilon (eps)",
    min_value=0.1,
    max_value=2.0,
    value=0.5,
    step=0.1
)

min_samples = st.slider(
    "Min Samples",
    min_value=2,
    max_value=20,
    value=5
)

# Train DBSCAN Model
dbscan = DBSCAN(
    eps=eps,
    min_samples=min_samples
)

clusters = dbscan.fit_predict(X_scaled)

df["Cluster"] = clusters

# Cluster Information
num_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
num_noise = list(clusters).count(-1)

st.subheader("Clustering Results")

col1, col2 = st.columns(2)

with col1:
    st.metric("Clusters Found", num_clusters)

with col2:
    st.metric("Noise Points", num_noise)

# Cluster Distribution
st.subheader("Cluster Distribution")
st.write(df["Cluster"].value_counts().sort_index())

# Visualization
st.subheader("Cluster Visualization")

fig, ax = plt.subplots(figsize=(8, 6))

scatter = ax.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=80
)

ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("DBSCAN Clustering")

plt.colorbar(scatter)

st.pyplot(fig)

# Clustered Data
st.subheader("Clustered Dataset")
st.dataframe(df.head())

# Cluster Statistics
valid_clusters = df[df["Cluster"] != -1]

if not valid_clusters.empty:
    st.subheader("Cluster Statistics")

    stats = valid_clusters.groupby("Cluster")[features].mean()

    st.dataframe(stats)

# Noise Points
noise_points = df[df["Cluster"] == -1]

if not noise_points.empty:
    st.subheader("Detected Noise Points (Outliers)")
    st.dataframe(noise_points)

st.success("DBSCAN Clustering Completed Successfully!")