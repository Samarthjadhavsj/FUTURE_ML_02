import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(filepath):
    """Load customer churn data from CSV file"""
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df, target_column='Churn'):
    """
    Preprocess customer churn data
    
    Args:
        df: Input dataframe
        target_column: Name of target column
    
    Returns:
        Preprocessed dataframe
    """
    # Make a copy
    df = df.copy()
    
    # Handle missing values
    df = df.fillna(df.median(numeric_only=True))
    
    # Encode categorical variables
    label_encoders = {}
    for column in df.select_dtypes(include=['object']).columns:
        if column != target_column and column != 'customerID':
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column].astype(str))
            label_encoders[column] = le
    
    # Drop customerID if exists
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    return df, label_encoders

def create_features(df):
    """Create additional features for churn prediction"""
    df = df.copy()
    
    # Example: Tenure groups
    if 'tenure' in df.columns:
        df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], 
                                     labels=['0-1 year', '1-2 years', '2-4 years', '4+ years'])
        # Convert to string then encode to numeric for XGBoost compatibility
        df['tenure_group'] = df['tenure_group'].astype(str)
        le = LabelEncoder()
        df['tenure_group'] = le.fit_transform(df['tenure_group'])
    
    # Example: Total charges per month
    if 'TotalCharges' in df.columns and 'MonthlyCharges' in df.columns:
        df['charges_ratio'] = df['TotalCharges'] / (df['MonthlyCharges'] + 1)
    
    return df

def split_features_target(df, target_column='Churn'):
    """Split dataframe into features and target"""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y
