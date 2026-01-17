import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

sns.set_style('whitegrid')

def plot_churn_distribution(df, churn_column='Churn'):
    """Plot churn distribution"""
    plt.figure(figsize=(8, 6))
    churn_counts = df[churn_column].value_counts()
    plt.pie(churn_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
            colors=['#4CAF50', '#F44336'], startangle=90)
    plt.title('Customer Churn Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('churn_distribution.png', dpi=300)
    plt.show()

def plot_feature_importance(feature_importance_df, top_n=10):
    """Plot top N important features"""
    plt.figure(figsize=(10, 6))
    top_features = feature_importance_df.head(top_n)
    plt.barh(top_features['feature'], top_features['importance'], color='steelblue')
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Important Features', fontsize=16, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    plt.show()

def plot_confusion_matrix(cm, labels=['No Churn', 'Churn']):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()

def plot_roc_curve(y_test, y_proba):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300)
    plt.show()

def plot_churn_by_feature(df, feature, churn_column='Churn'):
    """Plot churn rate by a specific feature"""
    plt.figure(figsize=(10, 6))
    churn_rate = df.groupby(feature)[churn_column].mean() * 100
    churn_rate.plot(kind='bar', color='coral')
    plt.title(f'Churn Rate by {feature}', fontsize=16, fontweight='bold')
    plt.xlabel(feature, fontsize=12)
    plt.ylabel('Churn Rate (%)', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'churn_by_{feature}.png', dpi=300)
    plt.show()
