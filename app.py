
import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Real Estate Market Intelligence",
    page_icon="🏠",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("final_real_estate_buyer_segments.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Buyer segmentation CSV file not found!")
    st.stop()

# Segment names
segment_names = {
    0: "Experienced High-Value Buyers",
    1: "Premium Property Buyers",
    2: "Mainstream Residential Buyers",
    3: "Corporate Property Buyers"
}

df["Segment"] = df["Cluster"].map(segment_names)

# Dashboard title
st.title("🏠 Real Estate Market Intelligence")
st.subheader("Buyer Segmentation and Investment Profiling")

st.write(
    "Machine Learning Based Real Estate Buyer Analysis"
)

st.divider()

# Sidebar filter
st.sidebar.header("Buyer Segment Filter")

selected_cluster = st.sidebar.selectbox(
    "Select Segment",
    ["All"] + sorted(df["Cluster"].dropna().unique().tolist())
)

if selected_cluster == "All":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["Cluster"] == selected_cluster
    ].copy()

# KPI metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Clients", len(filtered_df))

col2.metric(
    "Investment Buyers",
    int((filtered_df["investment_purpose"] == 1).sum())
)

col3.metric(
    "Company Clients",
    int((filtered_df["company_client"] == 1).sum())
)

col4.metric(
    "Loan Applicants",
    int((filtered_df["loan_applied_binary"] == 1).sum())
)

st.divider()

# Buyer segment distribution
st.subheader("Buyer Segment Distribution")

segment_counts = (
    df["Segment"].value_counts().reset_index()
)

segment_counts.columns = ["Segment", "Clients"]

fig1 = px.pie(
    segment_counts,
    names="Segment",
    values="Clients",
    hole=0.4
)

st.plotly_chart(fig1, use_container_width=True)

# Investment purpose analysis
st.subheader("Investment Purpose Analysis")

purpose_data = (
    filtered_df.groupby("Segment")["investment_purpose"]
    .mean().mul(100)
    .reset_index(name="Investment Buyers (%)")
)

fig2 = px.bar(
    purpose_data,
    x="Segment",
    y="Investment Buyers (%)",
    color="Segment",
    title="Investment Buyers by Segment"
)

st.plotly_chart(fig2, use_container_width=True)

# Loan behaviour
st.subheader("Loan Application Behaviour")

loan_data = (
    filtered_df.groupby("Segment")["loan_applied_binary"]
    .mean().mul(100)
    .reset_index(name="Loan Applicants (%)")
)

fig3 = px.bar(
    loan_data,
    x="Segment",
    y="Loan Applicants (%)",
    color="Segment",
    title="Loan Applicants by Segment"
)

st.plotly_chart(fig3, use_container_width=True)

# Average investment
st.subheader("Average Investment by Segment")

investment_data = (
    filtered_df.groupby("Segment")["total_investment"]
    .mean()
    .reset_index(name="Average Investment")
)

fig4 = px.bar(
    investment_data,
    x="Segment",
    y="Average Investment",
    color="Segment"
)

st.plotly_chart(fig4, use_container_width=True)

# Buyer details
st.subheader("Buyer Details")

display_columns = [
    "client_id",
    "client_type",
    "age",
    "acquisition_purpose",
    "property_count",
    "total_investment",
    "loan_applied",
    "Segment"
]

st.dataframe(
    filtered_df[display_columns],
    use_container_width=True,
    hide_index=True
)

# Download button
st.download_button(
    "Download Buyer Analysis",
    data=filtered_df.to_csv(index=False),
    file_name="buyer_analysis.csv",
    mime="text/csv"
)

st.success("Real Estate Dashboard Loaded Successfully!")
