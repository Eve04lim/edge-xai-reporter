import numpy as np
import pandas as pd
from typing import List, Tuple, Callable

# Optional SHAP import
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

def compute_permutation_importance(model, X: np.ndarray, metric_fn: Callable, feature_names: List[str] = None) -> pd.DataFrame:
    """
    Compute permutation importance for IsolationForest
    
    Args:
        model: Trained IsolationForest model
        X: Feature matrix (scaled)
        metric_fn: Function that computes metric from anomaly scores
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature importance scores
    """
    if feature_names is None:
        feature_names = ["mean", "std", "diff_mean", "maxmin_range"]
    
    # Baseline score
    baseline_scores = -model.score_samples(X)
    baseline_metric = metric_fn(baseline_scores)
    
    importance_scores = []
    
    for i in range(X.shape[1]):
        # Create permuted version
        X_perm = X.copy()
        np.random.shuffle(X_perm[:, i])
        
        # Compute metric with permuted feature
        perm_scores = -model.score_samples(X_perm)
        perm_metric = metric_fn(perm_scores)
        
        # Importance is the decrease in metric
        importance = baseline_metric - perm_metric
        importance_scores.append(importance)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    })
    
    # Sort by absolute importance
    importance_df = importance_df.reindex(
        importance_df['importance'].abs().sort_values(ascending=False).index
    )
    
    return importance_df

def topk_contributions_vector(x: np.ndarray, feature_names: List[str] = None, k: int = 3) -> List[Tuple[str, float]]:
    """
    Compute top-k feature contributions for a single sample using Z-score approximation
    
    Args:
        x: Single sample feature vector (scaled)
        feature_names: List of feature names
        k: Number of top features to return
        
    Returns:
        List of tuples (feature_name, contribution_score)
    """
    if feature_names is None:
        feature_names = ["mean", "std", "diff_mean", "maxmin_range"]
    
    # Use absolute values of scaled features as proxy for contribution
    # Higher absolute values indicate more deviation from normal
    contribution_scores = np.abs(x)
    
    # Get top-k indices
    top_indices = np.argsort(contribution_scores)[::-1][:k]
    
    # Return as list of tuples
    contributions = [
        (feature_names[i], float(contribution_scores[i])) 
        for i in top_indices
    ]
    
    return contributions

def analyze_sample_contributions(X: np.ndarray, anomaly_scores: np.ndarray, 
                               feature_names: List[str] = None, top_n: int = 10, k: int = 3) -> pd.DataFrame:
    """
    Analyze contributions for top-N anomalous samples
    
    Args:
        X: Feature matrix (scaled)
        anomaly_scores: Anomaly scores from IsolationForest
        feature_names: List of feature names
        top_n: Number of top anomalous samples to analyze
        k: Number of top contributing features per sample
        
    Returns:
        DataFrame with sample analysis
    """
    if feature_names is None:
        feature_names = ["mean", "std", "diff_mean", "maxmin_range"]
    
    # Get top-N anomalous samples
    top_indices = np.argsort(anomaly_scores)[::-1][:top_n]
    
    analysis_results = []
    
    for idx in top_indices:
        sample_x = X[idx]
        sample_score = anomaly_scores[idx]
        
        # Get top contributing features
        contributions = topk_contributions_vector(sample_x, feature_names, k)
        
        # Format contributions as string
        contrib_str = ", ".join([f"{name}: {score:.3f}" for name, score in contributions])
        
        analysis_results.append({
            'sample_idx': int(idx),
            'anomaly_score': float(sample_score),
            'top_contributions': contrib_str,
            'top_feature': contributions[0][0] if contributions else "N/A"
        })
    
    return pd.DataFrame(analysis_results)

# SHAP integration (placeholder for future enhancement)
def compute_shap_values(model, X: np.ndarray, background_samples: int = 100):
    """
    Compute SHAP values using KernelExplainer (if SHAP is available)
    
    Args:
        model: Trained IsolationForest model
        X: Feature matrix to explain
        background_samples: Number of background samples for KernelExplainer
        
    Returns:
        SHAP values array or None if SHAP is not available
    """
    if not SHAP_AVAILABLE:
        return None
    
    try:
        # Create background dataset
        background = X[:background_samples]
        
        # Define prediction function
        def predict_fn(x):
            return -model.score_samples(x)
        
        # Create explainer
        explainer = shap.KernelExplainer(predict_fn, background)
        
        # Compute SHAP values for subset of samples (to avoid long computation)
        shap_values = explainer.shap_values(X[:min(50, len(X))])
        
        return shap_values
    
    except Exception as e:
        print(f"SHAP computation failed: {e}")
        return None