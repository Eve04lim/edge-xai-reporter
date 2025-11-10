import numpy as np
import pandas as pd

def window_features(series: np.ndarray, w: int = 64) -> np.ndarray:
    """
    Extract windowed features from time series
    
    Args:
        series: 1D numpy array of time series values
        w: Window size for feature extraction
        
    Returns:
        2D numpy array where each row contains features for a window
        Features: [mean, std, diff_mean, maxmin_range]
    """
    n = len(series)
    if n < w:
        raise ValueError(f"Series length ({n}) must be >= window size ({w})")
    
    n_windows = n - w + 1
    features = np.zeros((n_windows, 4))
    
    for i in range(n_windows):
        window = series[i:i+w]
        
        # Feature 1: Mean
        features[i, 0] = np.mean(window)
        
        # Feature 2: Standard deviation
        features[i, 1] = np.std(window)
        
        # Feature 3: Mean of first differences
        if len(window) > 1:
            diffs = np.diff(window)
            features[i, 2] = np.mean(diffs)
        else:
            features[i, 2] = 0.0
            
        # Feature 4: Max-min range
        features[i, 3] = np.max(window) - np.min(window)
    
    return features

def align_dataframe(df: pd.DataFrame, w: int, X: np.ndarray) -> pd.DataFrame:
    """
    Align original dataframe with extracted features by skipping first (w-1) rows
    
    Args:
        df: Original dataframe with timestamp and feat_1 columns
        w: Window size used for feature extraction
        X: Feature matrix from window_features
        
    Returns:
        Aligned dataframe with original columns trimmed to match feature matrix
    """
    # Skip first (w-1) rows to align with feature matrix
    df_aligned = df.iloc[w-1:].copy()
    df_aligned = df_aligned.reset_index(drop=True)
    
    # Ensure lengths match
    if len(df_aligned) != len(X):
        min_len = min(len(df_aligned), len(X))
        df_aligned = df_aligned.iloc[:min_len]
    
    return df_aligned