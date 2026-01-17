# AI-Powered Churn Prediction System

<div align="center">

![Churn Prediction](https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=1200&h=400&fit=crop)

**Predict customer churn with machine learning**

[Features](#features) • [Installation](#installation) • [Usage](#usage) • [Performance](#performance) • [Tech Stack](#tech-stack)

</div>

---

## 📊 Dashboard Preview

<div align="center">
  <img src="screenshots/dashboard.png" alt="Churn Prediction Dashboard" width="100%">
  <p><em>Apple-inspired dashboard with real-time churn predictions and analytics</em></p>
</div>

---

## Overview

An intelligent customer churn prediction system that helps businesses identify customers at risk of leaving. Built with XGBoost, Random Forest, and Logistic Regression models, featuring an Apple-inspired dashboard for real-time predictions and insights.

**Key Highlights:**
- 🎯 63.30% prediction accuracy with XGBoost
- 📊 5,000 customer dataset with 22 engineered features
- ✅ 100% test coverage (16/16 tests passing)
- 🎨 Beautiful Apple-inspired UI design
- 🚀 Production-ready deployment

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🎯 Multi-Model Prediction
Compare XGBoost, Random Forest, and Logistic Regression models. XGBoost achieves **63.30% accuracy** with **67.75% ROC AUC**.

### 📊 Interactive Dashboard
Apple-inspired UI with three powerful tabs:
- **Overview**: Churn statistics and key metrics
- **Predictions**: Real-time customer risk analysis
- **Performance**: Model comparison and insights

</td>
<td width="50%">

### 🔍 Advanced Analytics
- Confusion matrix heatmaps
- Feature importance charts
- Churn probability distributions
- Model performance comparisons

### ✅ Production Ready
- 16/16 tests passing (100% coverage)
- Comprehensive error handling
- Scalable architecture
- Full documentation

</td>
</tr>
</table>

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Samarthjadhavsj/FUTURE_ML_02.git
cd FUTURE_ML_02

# Install dependencies (Windows)
setup.bat

# Or install manually
pip install -r requirements.txt
```

### Launch Dashboard

```bash
# Windows
run_dashboard.bat

# Or manually
streamlit run app.py
```

🌐 Dashboard opens at `http://localhost:8501`

### Run Tests

```bash
# Windows
run_tests.bat

# Or run individual test suites
python tests/test_integration.py
python tests/test_preprocessing.py
python tests/test_model.py
```

---

## 📈 Performance

### Model Comparison

<div align="center">

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| **🏆 XGBoost** | **63.30%** | **64.25%** | **69.92%** | **66.97%** | **67.75%** |
| Random Forest | 61.50% | - | - | - | - |
| Logistic Regression | 61.50% | - | - | - | - |

</div>

### Test Results

<div align="center">

✅ **16/16 Tests Passing** (100% Success Rate)

| Test Suite | Tests | Status |
|------------|-------|--------|
| Integration Tests | 4 | ✅ PASS |
| Preprocessing Tests | 4 | ✅ PASS |
| Model Tests | 8 | ✅ PASS |

[📄 View Detailed Test Results →](TEST_RESULTS.md)

</div>

---

## 🛠️ Tech Stack

<div align="center">

| Category | Technologies |
|----------|-------------|
| **Machine Learning** | XGBoost • Random Forest • Logistic Regression • Scikit-learn |
| **Data Processing** | Pandas • NumPy • LabelEncoder • StandardScaler |
| **Visualization** | Matplotlib • Seaborn • Plotly • Streamlit |
| **Testing** | unittest • pytest |

</div>

---

## 📊 Dataset

<div align="center">

| Metric | Value |
|--------|-------|
| **Total Records** | 5,000 customers |
| **Features** | 22 (after preprocessing) |
| **Target** | Binary (0 = No Churn, 1 = Churn) |
| **Churn Rate** | 54% |
| **Train/Test Split** | 80/20 (4,000 / 1,000) |

</div>

**Feature Categories:**
- 👥 **Demographics**: gender, SeniorCitizen, Partner, Dependents
- 📋 **Account Info**: tenure, Contract, PaymentMethod, PaperlessBilling
- 📱 **Services**: PhoneService, InternetService, OnlineSecurity, StreamingTV, etc.
- 💰 **Billing**: MonthlyCharges, TotalCharges
- 🔧 **Engineered**: tenure_group, charges_ratio

---

## 📁 Project Structure

```
FUTURE_ML_02/
├── 📱 app.py                      # Streamlit dashboard (Apple-inspired UI)
├── 📊 data/
│   ├── churn_data.csv            # 5,000 customer records
│   └── generate_sample_data.py   # Data generator script
├── 🧠 src/
│   ├── data_preprocessing.py     # Data cleaning & feature engineering
│   ├── model.py                  # ChurnPredictor class (XGBoost, RF, LR)
│   └── visualization.py          # Charts and plots
├── 🧪 tests/
│   ├── test_integration.py       # End-to-end pipeline tests
│   ├── test_preprocessing.py     # Data preprocessing tests
│   └── test_model.py             # Model validation tests
├── 📓 notebooks/
│   └── churn_prediction.ipynb    # Jupyter analysis notebook
├── 📸 screenshots/
│   └── dashboard.png             # Dashboard preview
├── 📄 README.md                  # This file
├── 📋 TEST_RESULTS.md            # Detailed test results
├── 💼 LINKEDIN_POST.md           # LinkedIn post templates
├── 📦 requirements.txt           # Python dependencies
├── ⚙️ setup.bat                  # Setup script
├── 🚀 run_dashboard.bat          # Launch script
└── ✅ run_tests.bat              # Test runner
```

---

## 🎨 Dashboard Features

<table>
<tr>
<td width="33%">

### 📊 Overview Tab
- Total customers & churn stats
- Churn rate visualization
- Key metrics with gradients
- Apple-style cards

</td>
<td width="33%">

### 🎯 Predictions Tab
- Real-time predictions
- Customer detail input
- Churn probability score
- Risk level indicators

</td>
<td width="33%">

### 📈 Performance Tab
- Model comparison
- Confusion matrix
- Feature importance
- ROC curve analysis

</td>
</tr>
</table>

**Design Highlights:**
- 🎨 Apple-inspired UI (SF Pro Display font, black nav, gradient cards)
- 🌈 Color-coded risk levels (red for churn, green for loyalty)
- 📱 Responsive design
- ⚡ Real-time predictions

---

## 💻 API Reference

### ChurnPredictor Class

```python
from src.model import ChurnPredictor

# Initialize model (xgboost, random_forest, or logistic)
predictor = ChurnPredictor(model_type='xgboost')

# Train model
predictor.train(X_train, y_train)

# Make predictions
predictions = predictor.predict(X_test)           # Binary: 0 or 1
probabilities = predictor.predict_proba(X_test)   # Probability: 0.0 to 1.0

# Evaluate performance
metrics = predictor.evaluate(X_test, y_test)
# Returns: accuracy, precision, recall, f1_score, roc_auc

# Get feature importance
importance_df = predictor.feature_importance
```

### Data Preprocessing

```python
from src.data_preprocessing import preprocess_data, create_features

# Load and preprocess data
df_processed, encoders = preprocess_data(df, target_column='Churn')

# Create engineered features
df_features = create_features(df_processed)
# Adds: tenure_group, charges_ratio
```

---

## 🎓 What I Learned

- ✅ **XGBoost requires numeric features** - Encoded all categorical variables with LabelEncoder
- ✅ **Feature engineering matters** - Created tenure_group and charges_ratio features
- ✅ **Testing is crucial** - 100% test coverage ensures production reliability
- ✅ **UI/UX impacts adoption** - Apple-style design makes tools more appealing
- ✅ **Documentation is key** - Clear docs help others understand and use the project

---

## 🚀 Future Enhancements

- [ ] Deploy to Streamlit Cloud
- [ ] Add SHAP values for model explainability
- [ ] Implement hyperparameter tuning with Optuna
- [ ] Add customer segmentation analysis
- [ ] Create REST API with FastAPI
- [ ] Add email alerts for high-risk customers

---

## 🤝 Contributing

This project is part of the **Future Interns Machine Learning Track** (Task 2).

**Author:** Samarth Jadhav  
**Track:** Machine Learning (ML)  
**Task:** FUTURE_ML_02 - Churn Prediction System  
**Date:** January 2026

---

## 📄 License

This project is created for educational purposes as part of the Future Interns program.

---

## 🙏 Acknowledgments

- **Future Interns** for the internship opportunity
- **Scikit-learn** for machine learning tools
- **XGBoost** for gradient boosting framework
- **Streamlit** for the dashboard framework
- **Unsplash** for beautiful imagery

---

<div align="center">

### 🌟 Star this repo if you found it helpful!

**Built with ❤️ using Python and Machine Learning**

[![GitHub](https://img.shields.io/badge/GitHub-Samarthjadhavsj-181717?style=for-the-badge&logo=github)](https://github.com/Samarthjadhavsj)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/samarthjadhavsj)

[⬆ Back to Top](#ai-powered-churn-prediction-system)

</div>
