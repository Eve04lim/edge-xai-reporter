import pandas as pd
from datetime import datetime
from typing import Optional

def format_anomaly_report(row: pd.Series, lang: str = "ja", top_feature: str = None, threshold: float = None) -> str:
    """
    Generate anomaly report text for a single anomaly
    
    Args:
        row: Pandas Series with timestamp, feat_1, anomaly_score columns
        lang: Language code ("ja" or "en")
        top_feature: Top contributing feature name (optional)
        threshold: Anomaly threshold (optional)
        
    Returns:
        Formatted anomaly report text
    """
    # Extract values and format
    timestamp = row['timestamp']
    if isinstance(timestamp, str):
        timestamp_str = timestamp
    else:
        timestamp_str = timestamp.strftime('%Y-%m-%d %H:%M:%S')
    
    feat_value = round(float(row['feat_1']), 3)
    anomaly_score = round(float(row['anomaly_score']), 3)
    
    # Determine severity level
    severity_level = "low"
    if threshold is not None:
        score_ratio = anomaly_score / threshold
        if score_ratio > 2.0:
            severity_level = "high"
        elif score_ratio > 1.5:
            severity_level = "medium"
        else:
            severity_level = "low"
    else:
        if anomaly_score > 1.0:
            severity_level = "high"
        elif anomaly_score > 0.5:
            severity_level = "medium"
        else:
            severity_level = "low"
    
    if lang == "en":
        return _format_english_report(timestamp_str, feat_value, anomaly_score, severity_level, top_feature)
    else:
        return _format_japanese_report(timestamp_str, feat_value, anomaly_score, severity_level, top_feature)

def _format_japanese_report(timestamp: str, feat_value: float, anomaly_score: float, 
                          severity: str, top_feature: Optional[str]) -> str:
    """Format Japanese anomaly report"""
    
    # Severity descriptions
    severity_map = {
        "high": "高",
        "medium": "中",
        "low": "軽微"
    }
    
    # Feature descriptions
    feature_map = {
        "mean": "平均値",
        "std": "標準偏差", 
        "diff_mean": "変化率",
        "maxmin_range": "変動幅"
    }
    
    severity_text = severity_map.get(severity, "不明")
    
    # Base report
    if severity == "high":
        base_text = f"【{severity_text}異常】{timestamp}に異常値を検出しました。"
    elif severity == "medium":  
        base_text = f"【{severity_text}異常】{timestamp}に異常の可能性があります。"
    else:
        base_text = f"【{severity_text}異常】{timestamp}に軽微な異常傾向が見られます。"
    
    # Add details
    details = f"測定値: {feat_value}, 異常スコア: {anomaly_score}"
    
    # Add feature contribution if available
    if top_feature and top_feature in feature_map:
        feature_desc = feature_map[top_feature]
        contribution_text = f"主な要因は{feature_desc}の変化と推定されます。"
    else:
        contribution_text = "詳細な要因分析が推奨されます。"
    
    return f"{base_text} {details} {contribution_text}"

def _format_english_report(timestamp: str, feat_value: float, anomaly_score: float,
                         severity: str, top_feature: Optional[str]) -> str:
    """Format English anomaly report"""
    
    # Severity descriptions
    severity_map = {
        "high": "HIGH",
        "medium": "MEDIUM", 
        "low": "LOW"
    }
    
    # Feature descriptions
    feature_map = {
        "mean": "mean value",
        "std": "standard deviation",
        "diff_mean": "change rate", 
        "maxmin_range": "value range"
    }
    
    severity_text = severity_map.get(severity, "UNKNOWN")
    
    # Base report
    if severity == "high":
        base_text = f"[{severity_text} ANOMALY] Anomaly detected at {timestamp}."
    elif severity == "medium":
        base_text = f"[{severity_text} ANOMALY] Potential anomaly at {timestamp}."
    else:
        base_text = f"[{severity_text} ANOMALY] Minor anomaly tendency observed at {timestamp}."
    
    # Add details
    details = f"Value: {feat_value}, Anomaly Score: {anomaly_score}"
    
    # Add feature contribution if available
    if top_feature and top_feature in feature_map:
        feature_desc = feature_map[top_feature]
        contribution_text = f"Primary factor appears to be changes in {feature_desc}."
    else:
        contribution_text = "Detailed factor analysis is recommended."
    
    return f"{base_text} {details} {contribution_text}"

def llm_enhance(text: str, lang: str = "ja") -> str:
    """
    Enhance report text using LLM (placeholder implementation)
    
    Args:
        text: Original report text
        lang: Language code
        
    Returns:
        Enhanced text (currently returns input unchanged)
    """
    # Future implementation: OpenAI API / transformers integration
    # For now, return unchanged to ensure no failures
    
    try:
        # Placeholder for future LLM integration
        # Example:
        # if os.getenv('OPENAI_API_KEY'):
        #     enhanced = call_openai_api(text, lang)
        #     return enhanced
        
        # No-op implementation - return original text
        return text
        
    except Exception as e:
        # Safety: never fail, always return original text
        print(f"LLM enhancement failed (non-critical): {e}")
        return text

def generate_summary_report(anomalies_df: pd.DataFrame, metadata: dict, lang: str = "ja") -> str:
    """
    Generate summary report for all anomalies
    
    Args:
        anomalies_df: DataFrame with anomaly data
        metadata: Model metadata
        lang: Language code
        
    Returns:
        Summary report text
    """
    total_anomalies = len(anomalies_df)
    avg_score = anomalies_df['anomaly_score'].mean()
    max_score = anomalies_df['anomaly_score'].max()
    
    if lang == "en":
        summary = f"""
# Anomaly Detection Summary Report

**Detection Parameters:**
- Window Size: {metadata.get('window_size', 'N/A')}
- Contamination Rate: {metadata.get('contamination', 'N/A')}
- Threshold: {metadata.get('threshold', 'N/A'):.4f}

**Results:**
- Total Anomalies Detected: {total_anomalies}
- Average Anomaly Score: {avg_score:.4f}
- Maximum Anomaly Score: {max_score:.4f}

**Individual Anomaly Reports:**
"""
    else:
        summary = f"""
# 異常検知サマリーレポート

**検知パラメータ:**
- ウィンドウサイズ: {metadata.get('window_size', 'N/A')}
- 異常率: {metadata.get('contamination', 'N/A')}
- 閾値: {metadata.get('threshold', 'N/A'):.4f}

**検知結果:**
- 検出異常数: {total_anomalies}件
- 平均異常スコア: {avg_score:.4f}
- 最大異常スコア: {max_score:.4f}

**個別異常レポート:**
"""
    
    return summary.strip()

def generate_markdown_report(anomalies_df: pd.DataFrame, reports: list, metadata: dict, lang: str = "ja") -> str:
    """
    Generate complete markdown report
    
    Args:
        anomalies_df: DataFrame with anomaly data
        reports: List of individual anomaly reports
        metadata: Model metadata
        lang: Language code
        
    Returns:
        Complete markdown report
    """
    # Generate summary
    summary = generate_summary_report(anomalies_df, metadata, lang)
    
    # Add individual reports
    individual_reports = "\n\n".join([f"{i+1}. {report}" for i, report in enumerate(reports)])
    
    # Combine
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    if lang == "en":
        footer = f"\n\n---\nGenerated at: {timestamp}"
    else:
        footer = f"\n\n---\n生成日時: {timestamp}"
    
    return f"{summary}\n\n{individual_reports}{footer}"