import numpy as np
import pandas as pd
import pytest
from src.features import window_features, align_dataframe


class TestFeatures:
    def test_window_features_shape(self):
        """Test that window_features returns correct shape"""
        # Simple dummy series
        series = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        w = 5
        
        features = window_features(series, w)
        
        # Should return (n_windows, 4) where n_windows = len(series) - w + 1
        expected_n_windows = len(series) - w + 1  # 10 - 5 + 1 = 6
        assert features.shape == (expected_n_windows, 4)
    
    def test_window_features_values(self):
        """Test that window_features returns reasonable values"""
        # Known series for predictable results
        series = np.array([1.0, 1.0, 1.0, 2.0, 2.0])
        w = 3
        
        features = window_features(series, w)
        
        # Should have 3 windows: [1,1,1], [1,1,2], [1,2,2]
        assert features.shape == (3, 4)
        
        # First window [1,1,1]: mean=1, std=0, diff_mean=0, range=0
        assert features[0, 0] == 1.0  # mean
        assert features[0, 1] == 0.0  # std
        assert features[0, 2] == 0.0  # diff_mean
        assert features[0, 3] == 0.0  # range
        
        # All features should be finite
        assert np.all(np.isfinite(features))
    
    def test_window_features_minimum_size(self):
        """Test that window_features handles edge cases"""
        # Series too short should raise error
        series = np.array([1.0, 2.0])
        w = 5
        
        with pytest.raises(ValueError):
            window_features(series, w)
    
    def test_window_features_single_window(self):
        """Test window_features with single window"""
        series = np.array([1.0, 2.0, 3.0])
        w = 3
        
        features = window_features(series, w)
        
        assert features.shape == (1, 4)
        assert features[0, 0] == 2.0  # mean of [1,2,3]
        assert features[0, 3] == 2.0  # range: 3-1=2
    
    def test_align_dataframe_shape(self):
        """Test that align_dataframe returns correct shape"""
        # Create dummy dataframe
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=10, freq='H'),
            'feat_1': np.arange(10)
        })
        
        # Create dummy features
        w = 4
        X = np.random.random((7, 4))  # 10 - 4 + 1 = 7 windows
        
        aligned_df = align_dataframe(df, w, X)
        
        # Should skip first (w-1) rows
        assert len(aligned_df) == len(X)
        assert len(aligned_df) == 7
        assert aligned_df.index.tolist() == list(range(7))
    
    def test_align_dataframe_content(self):
        """Test that align_dataframe preserves correct data"""
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=5, freq='H'),
            'feat_1': [10, 20, 30, 40, 50]
        })
        
        w = 3
        X = np.random.random((3, 4))  # 5 - 3 + 1 = 3 windows
        
        aligned_df = align_dataframe(df, w, X)
        
        # Should start from index (w-1) = 2 of original df
        assert aligned_df.iloc[0]['feat_1'] == 30  # Original df.iloc[2]
        assert aligned_df.iloc[-1]['feat_1'] == 50  # Original df.iloc[4]