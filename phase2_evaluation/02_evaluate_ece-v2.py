import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

def compute_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)
    
    if total_samples == 0:
        return 0.0

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        bin_size = np.sum(in_bin)
        
        if bin_size > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * (bin_size / total_samples)
            
    return ece

def locate_feature_csv():
    candidates = [
	"cached_ragtruth_features.csv",
       "../RAG_dataset/outputs/cached_ragtruth_features.csv"
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate features CSV")

def evaluate_ece_by_noise_tier(model_path="models/calibrated_pipeline.pkl"):
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained model file '{model_path}' not found. Please run 01_train_calibrated_model.py first.")
        return

    csv_path = locate_feature_csv()
    df = pd.read_csv(csv_path)
    pipeline = joblib.load(model_path)
    
    feature_cols = ['mean_logprob', 'emb_distance', 'nli_entailment']
    
    print("\n=================== CALIBRATION (ECE) BY NOISE TIER ===================")
    print(f"{'Noise Tier':<15} | {'Samples':<8} | {'AUROC':<8} | {'ECE (10 Bins)':<15} | {'Brier Score':<12}")
    print("-" * 70)
    
    for noise in sorted(df['noise_level'].unique()):
        sub_df = df[df['noise_level'] == noise].dropna(subset=feature_cols + ['is_hallucination'])
        if len(sub_df) == 0:
            continue
            
        X_sub = sub_df[feature_cols].values
        y_sub = sub_df['is_hallucination'].astype(int).values
        probs = pipeline.predict_proba(X_sub)[:, 1]
        
        auroc = roc_auc_score(y_sub, probs) if len(np.unique(y_sub)) > 1 else np.nan
        ece = compute_ece(y_sub, probs, n_bins=10)
        brier = brier_score_loss(y_sub, probs)
        
        tier_name = f"Noise {int(noise*100)}%"
        auroc_str = f"{auroc:.4f}" if not np.isnan(auroc) else "N/A"
        print(f"{tier_name:<15} | {len(sub_df):<8} | {auroc_str:<8} | {ece:<15.4f} | {brier:<12.4f}")

if __name__ == "__main__":
    evaluate_ece_by_noise_tier()
