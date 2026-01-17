import streamlit as st
import pandas as pd
import sys
sys.path.append('src')

from data_preprocessing import preprocess_data, split_features_target
from model import ChurnPredictor
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

# Apple-inspired page config
st.set_page_config(
    page_title="Churn Prediction",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Exact Apple website CSS (same as Task 1)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif;
        -webkit-font-smoothing: antialiased;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .main {
        background: #f5f5f7;
        padding: 0;
    }
    
    .block-container {
        padding: 0 !important;
        max-width: 100% !important;
    }
    
    .nav-bar {
        background: rgba(0,0,0,0.8);
        backdrop-filter: saturate(180%) blur(20px);
        padding: 12px 0;
        position: sticky;
        top: 0;
        z-index: 1000;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    
    .nav-content {
        max-width: 1200px;
        margin: 0 auto;
        padding: 0 40px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .nav-logo {
        font-size: 24px;
        font-weight: 700;
        color: white;
        letter-spacing: -0.5px;
    }
    
    .hero-section {
        background: #000;
        color: white;
        text-align: center;
        padding: 80px 40px 100px 40px;
    }
    
    .hero-title {
        font-size: 64px;
        font-weight: 700;
        letter-spacing: -2px;
        margin-bottom: 12px;
        line-height: 1.05;
    }
    
    .hero-subtitle {
        font-size: 28px;
        font-weight: 400;
        color: #a1a1a6;
        margin-bottom: 20px;
    }
    
    .hero-price {
        font-size: 17px;
        color: #86868b;
        margin-top: 8px;
    }
    
    .section-title {
        font-size: 48px;
        font-weight: 700;
        letter-spacing: -1.5px;
        color: #1d1d1f;
        text-align: center;
        margin: 80px 0 40px 0;
    }
    
    .section-subtitle {
        font-size: 21px;
        color: #86868b;
        text-align: center;
        margin-bottom: 60px;
    }
    
    .product-card {
        background: #000;
        border-radius: 28px;
        padding: 50px 40px;
        margin: 20px 0;
        color: white;
        transition: transform 0.3s ease;
        overflow: hidden;
        position: relative;
        min-height: 500px;
    }
    
    .product-card:hover {
        transform: scale(1.02);
    }
    
    .card-title {
        font-size: 40px;
        font-weight: 700;
        letter-spacing: -1px;
        margin-bottom: 8px;
    }
    
    .card-subtitle {
        font-size: 21px;
        color: #a1a1a6;
        margin-bottom: 12px;
    }
    
    .card-price {
        font-size: 14px;
        color: #86868b;
    }
    
    .metric-box {
        background: #fff;
        border-radius: 18px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    
    .metric-number {
        font-size: 48px;
        font-weight: 700;
        color: #1d1d1f;
        letter-spacing: -1px;
    }
    
    .metric-label {
        font-size: 14px;
        color: #86868b;
        margin-top: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .content-wrapper {
        max-width: 1200px;
        margin: 0 auto;
        padding: 0 40px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: transparent;
        border-bottom: 1px solid #d2d2d7;
        justify-content: center;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: none;
        color: #1d1d1f;
        font-size: 17px;
        font-weight: 500;
        padding: 16px 24px;
        border-radius: 0;
    }
    
    .stTabs [aria-selected="true"] {
        background: transparent;
        color: #0071e3;
        border-bottom: 2px solid #0071e3;
    }
    
    .stFileUploader {
        background: white;
        border-radius: 16px;
        padding: 24px;
        border: 2px dashed #d2d2d7;
    }
    
    .stSlider {
        padding: 20px 0;
    }
    
    .apple-footer {
        background: #f5f5f7;
        padding: 40px;
        text-align: center;
        color: #86868b;
        font-size: 12px;
        margin-top: 80px;
    }
</style>
""", unsafe_allow_html=True)

# Navigation Bar
st.markdown("""
<div class="nav-bar">
    <div class="nav-content">
        <div class="nav-logo">Churn Prediction</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Hero Section
st.markdown("""
<div class="hero-section">
    <div class="hero-title">Predict Customer Churn</div>
    <div class="hero-subtitle">Identify at-risk customers. Retain more revenue.</div>
    <div class="hero-price">Powered by XGBoost ML</div>
</div>
""", unsafe_allow_html=True)

# Main Content
st.markdown('<div class="content-wrapper">', unsafe_allow_html=True)

# Configuration
st.markdown('<div class="section-title">The latest.</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Take a look at what\'s new right now.</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div style="background: white; border-radius: 18px; padding: 30px; margin: 10px;">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Customer Data", type=['csv'])
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div style="background: white; border-radius: 18px; padding: 30px; margin: 10px;">', unsafe_allow_html=True)
    model_type = st.selectbox("Select Model", ['xgboost', 'random_forest', 'logistic', 'gradient_boosting'])
    st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv('data/churn_data.csv')

# Preprocess
df_processed, label_encoders = preprocess_data(df)
X, y = split_features_target(df_processed)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Metrics
st.markdown('<div style="margin: 60px 0;">', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="product-card">
        <div class="card-title">Total Customers</div>
        <div class="card-subtitle">Complete dataset.</div>
        <div class="card-price">{len(df)} records analyzed</div>
        <div style="margin-top: 60px; font-size: 80px; font-weight: 700; text-align: center;">
            {len(df)}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    churn_rate = (y.mean() * 100)
    st.markdown(f"""
    <div class="product-card" style="background: linear-gradient(135deg, #F44336 0%, #E91E63 100%);">
        <div class="card-title">Churn Rate</div>
        <div class="card-subtitle">At-risk customers.</div>
        <div class="card-price">Needs attention</div>
        <div style="margin-top: 60px; font-size: 80px; font-weight: 700; text-align: center;">
            {churn_rate:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    avg_tenure = df['tenure'].mean()
    st.markdown(f"""
    <div class="product-card" style="background: linear-gradient(135deg, #4CAF50 0%, #8BC34A 100%);">
        <div class="card-title">Avg Tenure</div>
        <div class="card-subtitle">Customer loyalty.</div>
        <div class="card-price">Months with service</div>
        <div style="margin-top: 60px; font-size: 80px; font-weight: 700; text-align: center;">
            {avg_tenure:.0f}
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Tabs
st.markdown('<div style="margin-top: 80px;">', unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Overview", "Predictions", "Performance"])

with tab1:
    st.markdown('<div style="margin: 40px 0;">', unsafe_allow_html=True)
    
    st.markdown('<div style="background: white; border-radius: 18px; padding: 40px; margin: 20px 0;">', unsafe_allow_html=True)
    
    churn_counts = df['Churn'].value_counts()
    fig = go.Figure(data=[go.Pie(
        labels=['No Churn', 'Churn'],
        values=churn_counts.values,
        marker=dict(colors=['#4CAF50', '#F44336']),
        hole=0.4
    )])
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Inter, sans-serif', size=14, color='#1d1d1f'),
        height=400,
        margin=dict(l=20, r=20, t=20, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div style="background: white; border-radius: 18px; padding: 30px; margin: 10px;">', unsafe_allow_html=True)
        churn_by_contract = df.groupby('Contract')['Churn'].mean() * 100
        fig = go.Figure(data=[go.Bar(
            x=churn_by_contract.index,
            y=churn_by_contract.values,
            marker=dict(color='#0071e3'),
            text=churn_by_contract.values.round(1),
            textposition='outside'
        )])
        fig.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter, sans-serif', color='#1d1d1f'),
            xaxis=dict(showgrid=False, title='Contract Type'),
            yaxis=dict(showgrid=True, gridcolor='#f5f5f7', title='Churn Rate (%)'),
            height=350,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div style="background: white; border-radius: 18px; padding: 30px; margin: 10px;">', unsafe_allow_html=True)
        tenure_bins = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], labels=['0-1yr', '1-2yr', '2-4yr', '4+yr'])
        churn_by_tenure = df.groupby(tenure_bins, observed=True)['Churn'].mean() * 100
        fig = go.Figure(data=[go.Bar(
            x=churn_by_tenure.index.astype(str),
            y=churn_by_tenure.values,
            marker=dict(color='#bf5af2'),
            text=churn_by_tenure.values.round(1),
            textposition='outside'
        )])
        fig.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter, sans-serif', color='#1d1d1f'),
            xaxis=dict(showgrid=False, title='Tenure'),
            yaxis=dict(showgrid=True, gridcolor='#f5f5f7', title='Churn Rate (%)'),
            height=350,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div style="margin: 40px 0;">', unsafe_allow_html=True)
    st.markdown('<div style="background: white; border-radius: 18px; padding: 40px;">', unsafe_allow_html=True)
    
    with st.spinner("Training AI model..."):
        predictor = ChurnPredictor(model_type=model_type)
        predictor.train(X_train, y_train)
    
    st.success("✓ Model trained successfully")
    
    if predictor.feature_importance is not None:
        st.markdown('<h2 style="font-size: 32px; font-weight: 700; margin: 40px 0 20px 0;">Top Features</h2>', unsafe_allow_html=True)
        top_features = predictor.feature_importance.head(10)
        fig = go.Figure(data=[go.Bar(
            y=top_features['feature'],
            x=top_features['importance'],
            orientation='h',
            marker=dict(color='#0071e3')
        )])
        fig.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter, sans-serif', color='#1d1d1f'),
            xaxis=dict(showgrid=True, gridcolor='#f5f5f7', title='Importance'),
            yaxis=dict(showgrid=False, title=''),
            height=400,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div></div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div style="margin: 40px 0;">', unsafe_allow_html=True)
    
    metrics = predictor.evaluate(X_test, y_test)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-number">{metrics['accuracy']*100:.1f}%</div>
            <div class="metric-label">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-number">{metrics['precision']*100:.1f}%</div>
            <div class="metric-label">Precision</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-number">{metrics['recall']*100:.1f}%</div>
            <div class="metric-label">Recall</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-number">{metrics['roc_auc']*100:.1f}%</div>
            <div class="metric-label">ROC AUC</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div style="background: white; border-radius: 18px; padding: 40px; margin: 40px 0;">', unsafe_allow_html=True)
    cm = predictor.get_confusion_matrix(X_test, y_test)
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['No Churn', 'Churn'],
        y=['No Churn', 'Churn'],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 20}
    ))
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Inter, sans-serif', color='#1d1d1f'),
        xaxis=dict(title='Predicted'),
        yaxis=dict(title='Actual'),
        height=400,
        margin=dict(l=20, r=20, t=20, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="apple-footer">
    <p>Built with XGBoost & Streamlit</p>
    <p style="margin-top: 8px;">Future Interns • Machine Learning Track</p>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
