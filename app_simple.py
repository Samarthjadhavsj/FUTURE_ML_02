import streamlit as st
import pandas as pd
import sys
sys.path.append('src')

from data_preprocessing import preprocess_data, split_features_target
from model import ChurnPredictor
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

# Page config
st.set_page_config(page_title="Churn Prediction", layout="wide")

# Simple Apple-style CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .main {
        background: #fbfbfd;
    }
    
    h1 {
        font-size: 56px;
        font-weight: 600;
        color: #1d1d1f;
        text-align: center;
        margin-bottom: 10px;
    }
    
    .subtitle {
        font-size: 28px;
        color: #6e6e73;
        text-align: center;
        margin-bottom: 40px;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-size: 17px;
        color: #1d1d1f;
    }
    
    .stTabs [aria-selected="true"] {
        color: #06c;
        border-bottom-color: #06c;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("<h1>Predict Customer Churn</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Identify at-risk customers. Retain more revenue.</p>", unsafe_allow_html=True)

# Load data
col1, col2 = st.columns([1, 1])
with col1:
    uploaded_file = st.file_uploader("Upload Customer Data", type=['csv'])
with col2:
    model_type = st.selectbox("Select Model", ['xgboost', 'random_forest', 'logistic'])

df = pd.read_csv(uploaded_file) if uploaded_file else pd.read_csv('data/churn_data.csv')

# Preprocess
df_processed, _ = preprocess_data(df)
X, y = split_features_target(df_processed)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Customers", f"{len(df):,}")
with col2:
    st.metric("Churn Rate", f"{y.mean()*100:.1f}%")
with col3:
    st.metric("Avg Tenure", f"{df['tenure'].mean():.0f} months")

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔮 Predictions", "📈 Performance"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn distribution
        churn_counts = df['Churn'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=['No Churn', 'Churn'],
            values=churn_counts.values,
            marker=dict(colors=['#4CAF50', '#F44336']),
            hole=0.4
        )])
        fig.update_layout(title="Churn Distribution", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Churn by contract
        churn_by_contract = df.groupby('Contract')['Churn'].mean() * 100
        fig = go.Figure(data=[go.Bar(
            x=churn_by_contract.index,
            y=churn_by_contract.values,
            marker=dict(color='#06c')
        )])
        fig.update_layout(title="Churn Rate by Contract Type", height=400)
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    with st.spinner("Training model..."):
        predictor = ChurnPredictor(model_type=model_type)
        predictor.train(X_train, y_train)
    
    st.success("✓ Model trained successfully")
    
    if predictor.feature_importance is not None:
        st.subheader("Top 10 Important Features")
        top_features = predictor.feature_importance.head(10)
        fig = go.Figure(data=[go.Bar(
            y=top_features['feature'],
            x=top_features['importance'],
            orientation='h',
            marker=dict(color='#06c')
        )])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    metrics = predictor.evaluate(X_test, y_test)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    with col2:
        st.metric("Precision", f"{metrics['precision']*100:.1f}%")
    with col3:
        st.metric("Recall", f"{metrics['recall']*100:.1f}%")
    with col4:
        st.metric("ROC AUC", f"{metrics['roc_auc']*100:.1f}%")
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = predictor.get_confusion_matrix(X_test, y_test)
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['No Churn', 'Churn'],
        y=['No Churn', 'Churn'],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}'
    ))
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("<p style='text-align: center; color: #6e6e73;'>Built with XGBoost & Streamlit • Future Interns ML Track</p>", unsafe_allow_html=True)
