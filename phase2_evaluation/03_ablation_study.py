import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss

def compute_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)
    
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
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features.csv",
        "../RAG_dataset/outputs/ragtruth_qa_phase1_features/ragtruth_qa_phase1_features.csv",
        "RAG_dataset/outputs/ragtruth_qa_phase1_features.csv",
        "ragtruth_qa_phase1_features.csv"
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate ragtruth_qa_phase1_features.csv")

def run_ablation_study():
    csv_path = locate_feature_csv()
    df = pd.read_csv(csv_path).dropna(subset=['mean_logprob', 'emb_distance', 'nli_entailment', 'is_hallucination'])
    
    feature_sets = {
        'LogProb Only (f_logprob)': ['mean_logprob'],
        'Embedding Distance Only (f_emb)': ['emb_distance'],
        'NLI Entailment Only (f_nli)': ['nli_entailment'],
        'LogProb + NLI': ['mean_logprob', 'nli_entailment'],
        'LogProb + EmbDistance': ['mean_logprob', 'emb_distance'],
        'Full Multi-Signal Fusion (All 3)': ['mean_logprob', 'emb_distance', 'nli_entailment']
    }
    
    results = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, cols in feature_sets.items():
        X = df[cols].values
        y = df['is_hallucination'].values
        
        aurocs, eces, briers = [], [], []
        
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', CalibratedClassifierCV(LogisticRegression(max_iter=1000), method='sigmoid', cv=3))
            ])
            pipeline.fit(X_tr, y_tr)
            probs = pipeline.predict_proba(X_te)[:, 1]
            
            aurocs.append(roc_auc_score(y_te, probs))
            eces.append(compute_ece(y_te, probs, n_bins=10))
            briers.append(brier_score_loss(y_te, probs))
            
        results.append({
            'Feature Set': name,
            'Mean AUROC': np.mean(aurocs),
            'Mean ECE': np.mean(eces),
            'Mean Brier': np.mean(briers)
        })
        
    res_df = pd.DataFrame(results)
    print("\n=================== FEATURE ABLATION RESULTS ===================")
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    run_ablation_study()
