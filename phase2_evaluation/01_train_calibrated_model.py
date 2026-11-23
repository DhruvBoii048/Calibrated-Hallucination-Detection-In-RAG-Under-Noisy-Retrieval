import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss

def locate_feature_csv():
    # Priority paths for ragtruth_qa_phase1_features.csv
    candidates = [
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features.csv",
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features/ragtruth_qa_phase1_features.csv",
        "RAG_dataset/outputs/ragtruth_qa_phase1_features.csv",
        "ragtruth_qa_phase1_features.csv"
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate ragtruth_qa_phase1_features.csv. Please ensure the file is present in RAG_dataset/outputs/")

def train_calibrated_fusion_model(output_model_path="models/calibrated_pipeline.pkl"):
    csv_path = locate_feature_csv()
    print(f"Loading Phase 1 features from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    feature_cols = ['mean_logprob', 'emb_distance', 'nli_entailment']
    target_col = 'is_hallucination'
    
    # Clean dataset
    df = df.dropna(subset=feature_cols + [target_col])
    X = df[feature_cols].values
    y = df[target_col].values
    
    # 80/20 Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Base Logistic Regression + 5-Fold Platt Scaling (Sigmoid)
    base_lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
    calibrated_clf = CalibratedClassifierCV(estimator=base_lr, method='sigmoid', cv=5)
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', calibrated_clf)
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Test set evaluation
    y_probs = pipeline.predict_proba(X_test)[:, 1] # P(Hallucination)
    auroc = roc_auc_score(y_test, y_probs)
    brier = brier_score_loss(y_test, y_probs)
    
    print("\n=== Model Training & Calibration Complete ===")
    print(f"Holdout Test AUROC:       {auroc:.4f}")
    print(f"Holdout Test Brier Score: {brier:.4f}")
    
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    joblib.dump(pipeline, output_model_path)
    print(f"Calibrated model saved to: {output_model_path}")

if __name__ == "__main__":
    train_calibrated_fusion_model()
