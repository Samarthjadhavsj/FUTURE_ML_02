import unittest
import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import ChurnPredictor

class TestChurnPredictor(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        # Create sample data
        np.random.seed(42)
        n_samples = 500
        
        self.X = pd.DataFrame({
            'tenure': np.random.randint(1, 72, n_samples),
            'MonthlyCharges': np.random.uniform(20, 120, n_samples),
            'TotalCharges': np.random.uniform(100, 8000, n_samples),
            'Contract': np.random.randint(0, 3, n_samples),
            'gender': np.random.randint(0, 2, n_samples),
            'SeniorCitizen': np.random.randint(0, 2, n_samples)
        })
        
        # Create target with some pattern
        self.y = ((self.X['tenure'] < 12) & (self.X['MonthlyCharges'] > 80)).astype(int)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
    
    def test_model_initialization(self):
        """Test if model initializes correctly"""
        for model_type in ['xgboost', 'random_forest', 'logistic', 'gradient_boosting']:
            predictor = ChurnPredictor(model_type=model_type)
            self.assertIsNotNone(predictor.model)
            print(f"✓ {model_type} initialization test passed")
    
    def test_train_xgboost(self):
        """Test if XGBoost model trains successfully"""
        predictor = ChurnPredictor(model_type='xgboost')
        model = predictor.train(self.X_train, self.y_train)
        
        self.assertIsNotNone(model)
        self.assertIsNotNone(predictor.feature_importance)
        print("✓ XGBoost training test passed")
    
    def test_train_random_forest(self):
        """Test if Random Forest model trains successfully"""
        predictor = ChurnPredictor(model_type='random_forest')
        model = predictor.train(self.X_train, self.y_train)
        
        self.assertIsNotNone(model)
        self.assertIsNotNone(predictor.feature_importance)
        print("✓ Random Forest training test passed")
    
    def test_predict(self):
        """Test if predictions are generated"""
        predictor = ChurnPredictor(model_type='xgboost')
        predictor.train(self.X_train, self.y_train)
        predictions = predictor.predict(self.X_test)
        
        self.assertEqual(len(predictions), len(self.X_test))
        self.assertTrue(all(p in [0, 1] for p in predictions))
        print("✓ Prediction test passed")
    
    def test_predict_proba(self):
        """Test if probability predictions are generated"""
        predictor = ChurnPredictor(model_type='xgboost')
        predictor.train(self.X_train, self.y_train)
        probabilities = predictor.predict_proba(self.X_test)
        
        self.assertEqual(len(probabilities), len(self.X_test))
        self.assertTrue(all(0 <= p <= 1 for p in probabilities))
        print("✓ Probability prediction test passed")
    
    def test_evaluate(self):
        """Test model evaluation metrics"""
        predictor = ChurnPredictor(model_type='xgboost')
        predictor.train(self.X_train, self.y_train)
        metrics = predictor.evaluate(self.X_test, self.y_test)
        
        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertIn('roc_auc', metrics)
        
        # Check if metrics are in valid range
        for metric_name, metric_value in metrics.items():
            self.assertGreaterEqual(metric_value, 0)
            self.assertLessEqual(metric_value, 1)
        
        print("✓ Evaluation metrics test passed")
    
    def test_confusion_matrix(self):
        """Test confusion matrix generation"""
        predictor = ChurnPredictor(model_type='xgboost')
        predictor.train(self.X_train, self.y_train)
        cm = predictor.get_confusion_matrix(self.X_test, self.y_test)
        
        self.assertEqual(cm.shape, (2, 2))
        self.assertEqual(cm.sum(), len(self.y_test))
        print("✓ Confusion matrix test passed")
    
    def test_feature_importance(self):
        """Test feature importance extraction"""
        predictor = ChurnPredictor(model_type='xgboost')
        predictor.train(self.X_train, self.y_train)
        
        self.assertIsNotNone(predictor.feature_importance)
        self.assertEqual(len(predictor.feature_importance), len(self.X_train.columns))
        self.assertIn('feature', predictor.feature_importance.columns)
        self.assertIn('importance', predictor.feature_importance.columns)
        print("✓ Feature importance test passed")

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Running Churn Prediction Model Tests")
    print("="*60 + "\n")
    
    unittest.main(verbosity=2)
