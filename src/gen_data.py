import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

def generate_synthetic_data():
    """Generate synthetic time series data with anomalies"""
    # Parameters
    n_points = 1440  # 24 hours of minute-level data
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    
    # Generate timestamps
    timestamps = [start_time + timedelta(minutes=i) for i in range(n_points)]
    
    # Base signal: sine wave with drift
    t = np.arange(n_points)
    base_signal = (
        2 * np.sin(2 * np.pi * t / 360) +  # 6-hour cycle
        0.5 * np.sin(2 * np.pi * t / 120) +  # 2-hour cycle
        0.001 * t  # Linear drift
    )
    
    # Add noise
    noise = np.random.normal(0, 0.2, n_points)
    feat_1 = base_signal + noise
    
    # Inject spike anomalies (10 locations)
    spike_locations = np.random.choice(n_points, 10, replace=False)
    for loc in spike_locations:
        feat_1[loc] += np.random.choice([-1, 1]) * np.random.uniform(3, 6)
    
    # Inject step anomaly (1 location)
    step_start = np.random.choice(range(200, n_points - 200))
    step_end = min(step_start + np.random.randint(50, 150), n_points)
    feat_1[step_start:step_end] += np.random.choice([-1, 1]) * np.random.uniform(2, 4)
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'feat_1': feat_1
    })
    
    return df

def main():
    """Generate and save synthetic data"""
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Generate data
    df = generate_synthetic_data()
    
    # Save to CSV
    output_path = 'data/sim_series.csv'
    df.to_csv(output_path, index=False)
    print(f"Synthetic data saved to {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

if __name__ == "__main__":
    main()