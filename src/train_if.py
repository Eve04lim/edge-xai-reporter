import numpy as np
import pandas as pd
import joblib
import os
import argparse
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
try:
    # モジュールとして実行（python -m src.train_if 等）
    from .features import window_features, align_dataframe
except Exception:
    # スクリプト直実行 / Streamlit 直叩き対策
    from src.features import window_features, align_dataframe

def fit_and_score(df: pd.DataFrame, w: int = 64, contamination: float = 0.02):
    """
    Fit IsolationForest and score anomalies
    
    Args:
        df: DataFrame with 'timestamp' and 'feat_1' columns
        w: Window size for feature extraction
        contamination: Expected proportion of anomalies
        
    Returns:
        tuple: (scored_df, metadata_dict)
    """
    # Extract features
    series = df['feat_1'].values
    X = window_features(series, w)
    
    # Align dataframe
    df_aligned = align_dataframe(df, w, X)
    
    # Fit scaler and transform features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit IsolationForest
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    iso_forest.fit(X_scaled)
    
    # Calculate anomaly scores (negative of score_samples for intuitive interpretation)
    anomaly_scores = -iso_forest.score_samples(X_scaled)
    
    # Calculate threshold for anomaly detection
    threshold = np.percentile(anomaly_scores, (1 - contamination) * 100)
    
    # Create anomaly labels
    anomaly_labels = (anomaly_scores > threshold).astype(int)
    
    # Create result dataframe
    result_df = df_aligned.copy()
    result_df['anomaly_score'] = anomaly_scores
    result_df['anomaly_label'] = anomaly_labels
    
    # Save models
    os.makedirs('models', exist_ok=True)
    joblib.dump(iso_forest, 'models/if_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Save metadata
    metadata = {
        'window_size': w,
        'contamination': contamination,
        'threshold': threshold,
        'n_anomalies': int(np.sum(anomaly_labels)),
        'feature_names': ['mean', 'std', 'diff_mean', 'maxmin_range']
    }
    joblib.dump(metadata, 'models/meta.pkl')
    
    return result_df, metadata

def main():
    """CLI interface for training IsolationForest"""
    parser = argparse.ArgumentParser(description='Train IsolationForest for anomaly detection')
    parser.add_argument('--csv', required=True, help='Path to input CSV file')
    parser.add_argument('--w', type=int, default=64, help='Window size for feature extraction')
    parser.add_argument('--contamination', type=float, default=0.02, help='Expected contamination ratio')
    parser.add_argument('--output', default='data/scored.csv', help='Output path for scored CSV')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from {args.csv}")
    df = pd.read_csv(args.csv)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Fit and score
    print(f"Training IsolationForest with w={args.w}, contamination={args.contamination}")
    result_df, metadata = fit_and_score(df, w=args.w, contamination=args.contamination)
    
    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    result_df.to_csv(args.output, index=False)
    
    print(f"Results saved to {args.output}")
    print(f"Detected {metadata['n_anomalies']} anomalies")
    print(f"Anomaly threshold: {metadata['threshold']:.4f}")
    print(f"Models saved to models/ directory")

if __name__ == "__main__":
    main()