import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

def plot_risk_coverage_curve(model_path="models/calibrated_pipeline.pkl", output_plot="results/risk_coverage_curve.png"):
    csv_path = locate_feature_csv()
    df = pd.read_csv(csv_path).dropna(subset=['mean_logprob', 'emb_distance', 'nli_entailment', 'is_hallucination'])
    pipeline = joblib.load(model_path)
    
    feature_cols = ['mean_logprob', 'emb_distance', 'nli_entailment']
    X = df[feature_cols].values
    y_true = df['is_hallucination'].values # 1 = Hallucination, 0 = Grounded
    
    # Grounded confidence = 1 - P(Hallucination)
    p_grounded = 1.0 - pipeline.predict_proba(X)[:, 1]
    
    thresholds = np.linspace(0.0, 1.0, 100)
    coverages, risks = [], []
    
    for tau in thresholds:
        accepted_mask = p_grounded >= tau
        coverage = np.mean(accepted_mask)
        risk = np.mean(y_true[accepted_mask]) if np.sum(accepted_mask) > 0 else 0.0
        
        coverages.append(coverage)
        risks.append(risk)
        
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(coverages, risks, label='Calibrated Multi-Signal Fusion', color='#1D4ED8', linewidth=2.5)
    plt.xlabel('Coverage (Fraction of Queries Answered)', fontsize=11)
    plt.ylabel('Empirical Risk (Hallucination Rate)', fontsize=11)
    plt.title('Selective Prediction: Risk vs. Coverage Trade-off', fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.gca().invert_xaxis() # 100% coverage on left
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300)
    print(f"Risk-Coverage plot saved successfully to: {output_plot}")

if __name__ == "__main__":
    plot_risk_coverage_curve()
