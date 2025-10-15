import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", layout="wide")

st.title("Customer Segmentation App")
st.write("Upload your customer data or use the sample dataset to perform customer segmentation using K-Means clustering.")

# Sample data
sample_data = {
    'Age': [25, 35, 45, 20, 35, 52, 23, 40, 60, 28],
    'Annual Income (k$)': [25, 45, 75, 28, 90, 55, 30, 85, 100, 35],
    'Spending Score (1-100)': [80, 20, 60, 90, 15, 30, 70, 50, 10, 95]
}

# Sidebar for user inputs
st.sidebar.header("Options")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("File uploaded successfully!")
else:
    df = pd.DataFrame(sample_data)
    st.sidebar.info("Using sample data. Upload a CSV file to use your own data.")

# Display the data
st.subheader("Customer Data")
st.dataframe(df)

# Select features for clustering
st.sidebar.subheader("Clustering Parameters")

# Get available columns
available_columns = df.columns.tolist()

# Set default columns, falling back to first two columns if defaults don't exist
default_columns = ['Annual Income (k$)', 'Spending Score (1-100)']
valid_defaults = [col for col in default_columns if col in available_columns]
if len(valid_defaults) < 2:
    valid_defaults = available_columns[:2]

features = st.sidebar.multiselect(
    "Select features for clustering (choose 2 or more)",
    available_columns,
    default=valid_defaults
)

n_clusters = st.sidebar.slider("Number of clusters", 2, 10, 5)

if len(features) < 2:
    st.warning("Please select at least 2 features for clustering.")
else:
    # Prepare data
    X = df[features].copy()
    
    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Plot the clusters
    st.subheader("Cluster Visualization")
    
    if len(features) == 2:
        # 2D Scatter plot
        fig = px.scatter(
            df, 
            x=features[0], 
            y=features[1],
            color='Cluster',
            title=f'Customer Segments (K={n_clusters})',
            labels={features[0]: features[0], features[1]: features[1]},
            color_continuous_scale=px.colors.sequential.Viridis
        )
    else:
        # For more than 2 features, use the first two for visualization
        fig = px.scatter_3d(
            df, 
            x=features[0], 
            y=features[1],
            z=features[2] if len(features) > 2 else features[0],
            color='Cluster',
            title=f'Customer Segments (K={n_clusters})',
            labels={features[0]: features[0], 
                   features[1]: features[1],
                   features[2]: features[2] if len(features) > 2 else ''},
            color_continuous_scale=px.colors.sequential.Viridis
        )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Cluster statistics
    st.subheader("Cluster Statistics")
    cluster_stats = df.groupby('Cluster')[features].mean().round(2)
    st.dataframe(cluster_stats)

st.sidebar.markdown("---")
st.sidebar.info(
    "This app uses K-Means clustering to segment customers based on their behavior. "
    "Upload your CSV file or use the sample data to get started."
)