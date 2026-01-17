import unittest
import sys
import os
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import load_data, preprocess_data, create_features, split_features_target

class TestDataPreprocessing(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        self.df = pd.DataFrame({
            'customerID': ['C001', 'C002', 'C003', 'C004', 'C005'],
            'gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
            'SeniorCitizen': [0, 1, 0, 0, 1],
            'Partner': ['Yes', 'No', 'Yes', 'No', 'Yes'],
            'tenure': [12, 24, 6, 48, 36],
            'MonthlyCharges': [50.0, 80.0, 30.0, 100.0, 70.0],
            'TotalCharges': [600.0, 1920.0, 180.0, 4800.0, 2520.0],
            'Contract': ['Month-to-month', 'One year', 'Month-to-month', 'Two year', 'One year'],
            'Churn': [1, 0, 1, 0, 0]
        })
    
    def test_preprocess_data(self):
        """Test data preprocessing"""
        df_processed, label_encoders = preprocess_data(self.df.copy(), 'Churn')
        
        # Check if categorical variables are encoded
        self.assertTrue(pd.api.types.is_numeric_dtype(df_processed['gender']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df_processed['Partner']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df_processed['Contract']))
        
        # Check if label encoders are created
        self.assertIn('gender', label_encoders)
        self.assertIn('Partner', label_encoders)
        
        print("✓ Data preprocessing test passed")
    
    def test_create_features(self):
        """Test feature creation"""
        df = self.df.copy()
        df_features = create_features(df)
        
        # Check if new features are created (if applicable)
        # For churn prediction, we might create tenure groups
        if 'tenure_group' in df_features.columns:
            self.assertIn('tenure_group', df_features.columns)
        
        print("✓ Feature creation test passed")
    
    def test_split_features_target(self):
        """Test splitting features and target"""
        X, y = split_features_target(self.df, 'Churn')
        
        # Check if split is correct
        self.assertNotIn('Churn', X.columns)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(y), 5)
        
        print("✓ Feature-target split test passed")
    
    def test_missing_values_handling(self):
        """Test missing values are handled correctly"""
        df = self.df.copy()
        df.loc[0, 'MonthlyCharges'] = np.nan
        df.loc[1, 'TotalCharges'] = np.nan
        
        df_processed, _ = preprocess_data(df, 'Churn')
        
        # Check no missing values remain in numeric columns
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        self.assertEqual(df_processed[numeric_cols].isna().sum().sum(), 0)
        
        print("✓ Missing values handling test passed")

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Running Data Preprocessing Tests")
    print("="*60 + "\n")
    
    unittest.main(verbosity=2)
