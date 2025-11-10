import numpy as np
import pandas as pd
import pytest
import tempfile
import os
from src.train_if import fit_and_score
from src.gen_data import generate_synthetic_data


class TestTrainIF:
    def test_fit_and_score_basic(self):
        """Test basic functionality of fit_and_score"""
        # Generate small synthetic dataset
        df = generate_synthetic_data()
        
        # Ensure we have enough data
        assert len(df) >= 64
        assert 'timestamp' in df.columns
        assert 'feat_1' in df.columns
        
        # Run training with small parameters for speed
        w = 32  # Smaller window for faster test
        contamination = 0.05
        
        result_df, metadata = fit_and_score(df, w=w, contamination=contamination)
        
        # Check result dataframe has required columns
        required_cols = ['timestamp', 'feat_1', 'anomaly_score', 'anomaly_label']
        for col in required_cols:
            assert col in result_df.columns
        
        # Check shapes
        expected_len = len(df) - w + 1
        assert len(result_df) == expected_len
        
        # Check score and label ranges
        assert np.all(np.isfinite(result_df['anomaly_score']))
        assert np.all(result_df['anomaly_label'].isin([0, 1]))
        
        # Check metadata
        assert isinstance(metadata, dict)
        assert 'threshold' in metadata
        assert 'n_anomalies' in metadata
        assert 'window_size' in metadata
        assert isinstance(metadata['threshold'], (int, float))
        assert isinstance(metadata['n_anomalies'], int)
        assert metadata['window_size'] == w
        
        # Threshold should be a reasonable number
        assert metadata['threshold'] > 0
        assert np.isfinite(metadata['threshold'])
    
    def test_fit_and_score_anomaly_detection(self):
        """Test that some anomalies are detected"""
        df = generate_synthetic_data()
        
        result_df, metadata = fit_and_score(df, w=32, contamination=0.02)
        
        # Should detect some anomalies (generated data has injected anomalies)
        n_anomalies = metadata['n_anomalies']
        assert n_anomalies > 0
        assert n_anomalies < len(result_df)  # Not everything should be anomalous
        
        # Anomaly count should match labels
        label_count = result_df['anomaly_label'].sum()
        assert label_count == n_anomalies
    
    def test_fit_and_score_different_parameters(self):
        """Test with different window sizes and contamination rates"""
        df = generate_synthetic_data()
        
        # Test different window sizes
        for w in [16, 32, 48]:
            if len(df) >= w:
                result_df, metadata = fit_and_score(df, w=w, contamination=0.03)
                assert metadata['window_size'] == w
                assert len(result_df) == len(df) - w + 1
        
        # Test different contamination rates
        for contamination in [0.01, 0.05, 0.1]:
            result_df, metadata = fit_and_score(df, w=32, contamination=contamination)
            # Higher contamination should generally detect more anomalies
            # But this is not guaranteed, so we just check it runs
            assert metadata['n_anomalies'] >= 0
    
    def test_fit_and_score_model_persistence(self):
        """Test that models are saved correctly"""
        df = generate_synthetic_data()
        
        # Clean up any existing models
        model_files = ['models/if_model.pkl', 'models/scaler.pkl', 'models/meta.pkl']
        for file_path in model_files:
            if os.path.exists(file_path):
                os.remove(file_path)
        
        result_df, metadata = fit_and_score(df, w=32, contamination=0.02)
        
        # Check that model files are created
        for file_path in model_files:
            assert os.path.exists(file_path), f"{file_path} should be created"
    
    def test_fit_and_score_insufficient_data(self):
        """Test behavior with insufficient data"""
        # Create very small dataframe
        small_df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=10, freq='H'),
            'feat_1': np.random.randn(10)
        })
        
        # Should handle gracefully or raise informative error
        # Window size larger than data should cause issues in feature extraction
        try:
            result_df, metadata = fit_and_score(small_df, w=32, contamination=0.02)
        except (ValueError, IndexError) as e:
            # Expected - window too large for data
            assert "window" in str(e).lower() or "shape" in str(e).lower()
    
    def test_fit_and_score_edge_contamination(self):
        """Test edge cases for contamination parameter"""
        df = generate_synthetic_data()
        
        # Very low contamination
        result_df, metadata = fit_and_score(df, w=32, contamination=0.001)
        assert metadata['n_anomalies'] >= 0
        
        # Higher contamination (but still reasonable)
        result_df, metadata = fit_and_score(df, w=32, contamination=0.2)
        assert metadata['n_anomalies'] >= 0
        assert metadata['n_anomalies'] <= len(result_df)