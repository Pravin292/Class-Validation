import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import json
import os

def train_and_evaluate():
    # Load Iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    # Define the pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Cross-validation setup
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Perform cross-validation
    cv_results = cross_validate(
        pipeline, X, y, cv=cv, 
        scoring=['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted'],
        return_train_score=True
    )

    # Calculate statistics
    results_summary = {
        "fold_accuracies": cv_results['test_accuracy'].tolist(),
        "mean_accuracy": float(np.mean(cv_results['test_accuracy'])),
        "std_accuracy": float(np.std(cv_results['test_accuracy'])),
        "precision": float(np.mean(cv_results['test_precision_weighted'])),
        "recall": float(np.mean(cv_results['test_recall_weighted'])),
        "f1_score": float(np.mean(cv_results['test_f1_weighted'])),
        "feature_names": feature_names.tolist(),
        "target_names": target_names.tolist()
    }

    # Save the results
    with open('cv_results.json', 'w') as f:
        json.dump(results_summary, f, indent=4)

    # Train final model on all data
    pipeline.fit(X, y)
    
    # Save the model
    joblib.dump(pipeline, 'model_pipeline.pkl')
    
    print("Training and Cross-Validation complete. Results saved.")

if __name__ == "__main__":
    train_and_evaluate()