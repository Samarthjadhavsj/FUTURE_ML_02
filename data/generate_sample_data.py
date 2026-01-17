import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate sample customer churn data
n_samples = 5000

print("Generating sample customer churn data...")

# Customer demographics
customer_id = [f'CUST{i:05d}' for i in range(1, n_samples + 1)]
gender = np.random.choice(['Male', 'Female'], n_samples)
senior_citizen = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
partner = np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5])
dependents = np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7])

# Services
tenure = np.random.randint(1, 73, n_samples)
phone_service = np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1])
multiple_lines = np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.4, 0.4, 0.2])
internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.45, 0.2])
online_security = np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2])
online_backup = np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.35, 0.45, 0.2])
device_protection = np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.35, 0.45, 0.2])
tech_support = np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2])
streaming_tv = np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.4, 0.2])
streaming_movies = np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.4, 0.2])

# Contract and billing
contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.25, 0.2])
paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
payment_method = np.random.choice([
    'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
], n_samples, p=[0.35, 0.2, 0.25, 0.2])

# Charges
monthly_charges = np.random.uniform(18.0, 120.0, n_samples)
total_charges = monthly_charges * tenure + np.random.normal(0, 50, n_samples)
total_charges = np.maximum(total_charges, monthly_charges)  # Ensure total >= monthly

# Churn (target variable)
# Higher churn probability for:
# - Month-to-month contracts
# - Short tenure
# - High monthly charges
# - Electronic check payment
# - No online security/tech support

churn_prob = np.zeros(n_samples)

for i in range(n_samples):
    prob = 0.15  # Base probability
    
    # Contract type
    if contract[i] == 'Month-to-month':
        prob += 0.25
    elif contract[i] == 'One year':
        prob += 0.05
    
    # Tenure
    if tenure[i] < 12:
        prob += 0.20
    elif tenure[i] < 24:
        prob += 0.10
    
    # Monthly charges
    if monthly_charges[i] > 80:
        prob += 0.15
    
    # Payment method
    if payment_method[i] == 'Electronic check':
        prob += 0.10
    
    # Services
    if online_security[i] == 'No':
        prob += 0.08
    if tech_support[i] == 'No':
        prob += 0.08
    
    # Senior citizen
    if senior_citizen[i] == 1:
        prob += 0.05
    
    churn_prob[i] = min(prob, 0.95)  # Cap at 95%

churn = (np.random.random(n_samples) < churn_prob).astype(int)

# Create dataframe
df = pd.DataFrame({
    'customerID': customer_id,
    'gender': gender,
    'SeniorCitizen': senior_citizen,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges.round(2),
    'TotalCharges': total_charges.round(2),
    'Churn': churn
})

# Save to CSV
df.to_csv('churn_data.csv', index=False)

print(f"Generated {len(df)} customer records")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nChurn distribution:")
print(df['Churn'].value_counts())
print(f"Churn rate: {df['Churn'].mean()*100:.2f}%")
print(f"\nBasic statistics:")
print(df[['tenure', 'MonthlyCharges', 'TotalCharges']].describe())
