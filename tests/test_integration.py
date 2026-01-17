import unittest
import sys
import os
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import preprocess_data, create_features, split_features_target
from src.model import ChurnPredictor
from sklearn.model_selection import train_test_split

class TestIntegration(unittest.TestCase):
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline from data loading to prediction"""
        print("\n" + "="*60)
        print("Running End-to-End Integration Test")
        print("="*60 + "\n")
        
        # Step 1: Load sample data
        print("Step 1: Loading sample data...")
        df = pd.read_csv('data/churn_data.csv')
        print(f"✓ Loaded {len(df)} customer records")
        
        # Step 2: Preprocess data
        print("\nStep 2: Preprocessing data...")
        df_processed, label_encoders = preprocess_data(df, 'Churn')
        df_processed = create_features(df_processed)
        print(f"✓ Data preprocessed with {len(df_processed.columns)} features")
        
        # Step 3: Split features and target
        print("\nStep 3: Splitting features and target...")
        X, y = split_features_target(df_processed, 'Churn')
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"✓ Training set: {len(X_train)} samples")
        print(f"✓ Test set: {len(X_test)} samples")
        
        # Step 4: Train model
        print("\nStep 4: Training XGBoost model...")
        predictor = ChurnPredictor(model_type='xgboost')
        model = predictor.train(X_train, y_train)
        self.assertIsNotNone(model)
        print("✓ Model trained successfully")
        
        # Step 5: Make predictions
        print("\nStep 5: Making predictions...")
        predictions = predictor.predict(X_test)
        probabilities = predictor.predict_proba(X_test)
        self.assertEqual(len(predictions), len(X_test))
        self.assertEqual(len(probabilities), len(X_test))
        print(f"✓ Generated {len(predictions)} predictions")
        
        # Step 6: Evaluate model
        print("\nStep 6: Evaluating model performance...")
        metrics = predictor.evaluate(X_test, y_test)
        print(f"✓ Accuracy: {metrics['accuracy']*100:.2f}%")
        print(f"✓ Precision: {metrics['precision']*100:.2f}%")
        print(f"✓ Recall: {metrics['recall']*100:.2f}%")
        print(f"✓ F1 Score: {metrics['f1_score']*100:.2f}%")
        print(f"✓ ROC AUC: {metrics['roc_auc']*100:.2f}%")
        
        # Assertions
        self.assertGreater(metrics['accuracy'], 0.5)  # Better than random
        self.assertGreater(metrics['roc_auc'], 0.5)
        
        print("\n" + "="*60)
        print("✓ End-to-End Pipeline Test PASSED")
        print("="*60 + "\n")
    
    def test_multiple_models_comparison(self):
        """Test training and comparing multiple models"""
        print("\nTesting multiple models...")
        
        df = pd.read_csv('data/churn_data.csv')
        df_processed, _ = preprocess_data(df, 'Churn')
        X, y = split_features_target(df_processed, 'Churn')
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        models = ['xgboost', 'random_forest', 'logistic']
        results = {}
        
        for model_type in models:
            predictor = ChurnPredictor(model_type=model_type)
            predictor.train(X_train, y_train)
            metrics = predictor.evaluate(X_test, y_test)
            results[model_type] = metrics['accuracy']
            print(f"✓ {model_type}: Accuracy = {metrics['accuracy']*100:.2f}%")
        
        # All models should perform better than random
        for model_type, accuracy in results.items():
            self.assertGreater(accuracy, 0.5)
    
    def test_data_quality_checks(self):
        """Test data quality validations"""
        print("\nTesting data quality checks...")
        
        df = pd.read_csv('data/churn_data.csv')
        
        # Check for required columns
        required_cols = ['Churn', 'tenure', 'MonthlyCharges']
        for col in required_cols:
            self.assertIn(col, df.columns)
        print("✓ Required columns present")
        
        # Check data types
        self.assertTrue(pd.api.types.is_numeric_dtype(df['tenure']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df['MonthlyCharges']))
        print("✓ Data types correct")
        
        # Check target variable
        self.assertTrue(set(df['Churn'].unique()).issubset({0, 1}))
        print("✓ Target variable valid")
    
    def test_prediction_consistency(self):
        """Test if predictions are consistent"""
        print("\nTesting prediction consistency...")
        
        df = pd.read_csv('data/churn_data.csv')
        df_processed, _ = preprocess_data(df, 'Churn')
        X, y = split_features_target(df_processed, 'Churn')
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        predictor = ChurnPredictor(model_type='xgboost')
        predictor.train(X_train, y_train)
        
        # Make predictions twice
        pred1 = predictor.predict(X_test)
        pred2 = predictor.predict(X_test)
        
        # Should be identical
        self.assertTrue(np.array_equal(pred1, pred2))
        print("✓ Predictions are consistent")

if __name__ == '__main__':
    unittest.main(verbosity=2)
