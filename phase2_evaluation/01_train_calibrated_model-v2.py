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
    candidates = [
	"cached_ragtruth_features.csv",
        "../RAG_dataset/outputs/cached_ragtruth_features.csv",
	"ragtruth_qa_phase1_features.csv",
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features.csv",
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features/ragtruth_qa_phase1_features.csv",
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features"
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate ragtruth_qa_phase1_features.csv in RAG_dataset/outputs/")

def train_calibrated_fusion_model(output_model_path="models/calibrated_pipeline.pkl"):
    csv_path = locate_feature_csv()
    print(f"Loading Phase 1 features from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    feature_cols = ['mean_logprob', 'emb_distance', 'nli_entailment']
    target_col = 'is_hallucination'
    
    df = df.dropna(subset=feature_cols + [target_col])
    
    # Convert target to int
    df[target_col] = df[target_col].astype(int)
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Check class counts
    unique_classes, class_counts = np.unique(y, return_counts=True)
    class_dict = dict(zip(unique_classes, class_counts))
    print(f"Dataset total samples: {len(y)}")
    print(f"Class distribution: {class_dict}")
    
    if len(unique_classes) < 2:
        print("\n[ERROR] The dataset contains only a single class (all 0s or all 1s).")
        print("Calibrated classification requires samples for both grounded (0) and hallucinated (1) outputs.")
        print("Please ensure feature extraction was performed on a dataset split containing hallucinations.")
        return
        
    min_class_count = min(class_counts)
    if min_class_count < 2:
        print(f"\n[ERROR] The minority class has only {min_class_count} sample(s). At least 2 samples are required for train/test split.")
        return

    # Determine train/test split ability
    use_stratify = y if min_class_count >= 2 else None
    test_sz = 0.20 if len(y) >= 10 else 0.50
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_sz, random_state=42, stratify=use_stratify
    )
    
    # Calculate optimal CV folds based on training set class distribution
    train_unique, train_counts = np.unique(y_train, return_counts=True)
    if len(train_unique) < 2 or min(train_counts) < 2:
        print("\n[ERROR] Training split has fewer than 2 examples for one class. Need a larger feature dataset.")
        return
        
    min_train_samples = min(train_counts)
    # Dynamically select cv: up to 5, but capped by the minority class count in y_train
    n_cv = max(2, min(5, min_train_samples))
    print(f"Using {n_cv}-fold cross-validation for Platt Scaling calibration (minority class train samples: {min_train_samples}).")
    
    base_lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
    calibrated_clf = CalibratedClassifierCV(estimator=base_lr, method='sigmoid', cv=n_cv)
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', calibrated_clf)
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Test set evaluation
    y_probs = pipeline.predict_proba(X_test)[:, 1] # P(Hallucination)
    auroc = roc_auc_score(y_test, y_probs) if len(np.unique(y_test)) > 1 else float('nan')
    brier = brier_score_loss(y_test, y_probs)
    
    print("\n=== Model Training & Calibration Complete ===")
    print(f"Holdout Test AUROC:       {auroc:.4f}" if not np.isnan(auroc) else "Holdout Test AUROC: N/A (Single class in test set)")
    print(f"Holdout Test Brier Score: {brier:.4f}")
    
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    joblib.dump(pipeline, output_model_path)
    print(f"Calibrated model saved to: {output_model_path}")

if __name__ == "__main__":
    train_calibrated_fusion_model()
