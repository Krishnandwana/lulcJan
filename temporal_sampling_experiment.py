"""
Temporal Sampling Strategy Experiment
Tests how different year combinations affect prediction accuracy
Goal: Predict 2020 using various combinations of years 2013-2019
"""
import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load merged data."""
    print("Loading data...")
    df = pd.read_csv('../merged_ordered_data.csv', nrows=50000)
    print(f"Loaded: {df.shape}")
    return df

def prepare_features(df, indices, train_years, target_year):
    """Prepare features from selected years."""
    X_list = []
    y_dict = {}
    
    for idx in indices:
        # Get features from training years
        feature_cols = [f"{idx}_{year}" for year in train_years if f"{idx}_{year}" in df.columns]
        target_col = f"{idx}_{target_year}"
        
        if len(feature_cols) < 2 or target_col not in df.columns:
            continue
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Remove NaN rows
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X_clean = X[valid]
        y_clean = y[valid]
        
        # Check if data is valid (not all zeros)
        if len(y_clean) > 100 and np.abs(y_clean).max() > 0.01:
            y_dict[idx] = (X_clean, y_clean, feature_cols)
    
    return y_dict

def evaluate_model(X, y, model_type='gb'):
    """Train and evaluate model with train/test split."""
    # Split 80/20
    n_train = int(len(X) * 0.8)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    if model_type == 'gb':
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    elif model_type == 'rf':
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        model = Ridge(alpha=1.0)
    
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    return r2, mae, rmse

def test_year_combinations(df, indices, all_years, target_year, model_type='gb'):
    """Test different year sampling strategies."""
    results = []
    
    # Strategy 1: All years
    print("\n1. Testing: ALL YEARS")
    strategy_name = "All Years"
    years_used = all_years
    data = prepare_features(df, indices, years_used, target_year)
    
    for idx in data:
        X, y, cols = data[idx]
        r2, mae, rmse = evaluate_model(X, y, model_type)
        results.append({
            'Strategy': strategy_name,
            'Years_Used': str(years_used),
            'Num_Years': len(years_used),
            'Index': idx,
            'R2': r2,
            'MAE': mae,
            'RMSE': rmse
        })
        print(f"  {idx}: R²={r2:.4f}, MAE={mae:.4f}, Years={years_used}")
    
    # Strategy 2: Alternate years
    print("\n2. Testing: ALTERNATE YEARS")
    for start_idx in [0, 1]:
        years_used = all_years[start_idx::2]
        strategy_name = f"Alternate (start {all_years[start_idx]})"
        data = prepare_features(df, indices, years_used, target_year)
        
        for idx in data:
            X, y, cols = data[idx]
            r2, mae, rmse = evaluate_model(X, y, model_type)
            results.append({
                'Strategy': strategy_name,
                'Years_Used': str(years_used),
                'Num_Years': len(years_used),
                'Index': idx,
                'R2': r2,
                'MAE': mae,
                'RMSE': rmse
            })
            print(f"  {idx}: R²={r2:.4f}, MAE={mae:.4f}, Years={years_used}")
    
    # Strategy 3: Every 3rd year
    print("\n3. Testing: EVERY 3RD YEAR")
    for start_idx in [0, 1, 2]:
        years_used = all_years[start_idx::3]
        if len(years_used) < 2:
            continue
        strategy_name = f"Every 3rd (start {all_years[start_idx]})"
        data = prepare_features(df, indices, years_used, target_year)
        
        for idx in data:
            X, y, cols = data[idx]
            r2, mae, rmse = evaluate_model(X, y, model_type)
            results.append({
                'Strategy': strategy_name,
                'Years_Used': str(years_used),
                'Num_Years': len(years_used),
                'Index': idx,
                'R2': r2,
                'MAE': mae,
                'RMSE': rmse
            })
            print(f"  {idx}: R²={r2:.4f}, MAE={mae:.4f}, Years={years_used}")
    
    # Strategy 4: Only recent years (last 3)
    print("\n4. Testing: RECENT YEARS ONLY (last 3)")
    years_used = all_years[-3:]
    strategy_name = "Recent 3 Years"
    data = prepare_features(df, indices, years_used, target_year)
    
    for idx in data:
        X, y, cols = data[idx]
        r2, mae, rmse = evaluate_model(X, y, model_type)
        results.append({
            'Strategy': strategy_name,
            'Years_Used': str(years_used),
            'Num_Years': len(years_used),
            'Index': idx,
            'R2': r2,
            'MAE': mae,
            'RMSE': rmse
        })
        print(f"  {idx}: R²={r2:.4f}, MAE={mae:.4f}, Years={years_used}")
    
    # Strategy 5: Only early years (first 3)
    print("\n5. Testing: EARLY YEARS ONLY (first 3)")
    years_used = all_years[:3]
    strategy_name = "Early 3 Years"
    data = prepare_features(df, indices, years_used, target_year)
    
    for idx in data:
        X, y, cols = data[idx]
        r2, mae, rmse = evaluate_model(X, y, model_type)
        results.append({
            'Strategy': strategy_name,
            'Years_Used': str(years_used),
            'Num_Years': len(years_used),
            'Index': idx,
            'R2': r2,
            'MAE': mae,
            'RMSE': rmse
        })
        print(f"  {idx}: R²={r2:.4f}, MAE={mae:.4f}, Years={years_used}")
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    print("=" * 70)
    print("TEMPORAL SAMPLING STRATEGY EXPERIMENT")
    print("=" * 70)
    print("Objective: Predict 2023 using different combinations of 2013-2022")
    print("=" * 70 + "\n")
    
    # Load data
    df = load_data()
    
    # Define indices and years
    indices = ['NDVI', 'NDWI', 'NDBI', 'BAEI', 'MI', 'UI']
    all_years = [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022]
    target_year = 2023
    
    # Test with different models
    for model_name, model_type in [('Gradient Boosting', 'gb'), ('Random Forest', 'rf'), ('Ridge', 'ridge')]:
        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)
        
        results = test_year_combinations(df, indices, all_years, target_year, model_type)
        
        # Save results
        output_file = f'temporal_sampling_results_{model_type}.csv'
        results.to_csv(output_file, index=False)
        print(f"\n✓ Saved: {output_file}")
        
        # Print summary
        print("\n" + "-" * 70)
        print("SUMMARY BY STRATEGY")
        print("-" * 70)
        summary = results.groupby('Strategy').agg({
            'R2': ['mean', 'std', 'max'],
            'Num_Years': 'first'
        }).round(4)
        print(summary)
    
    print("\n" + "=" * 70)
    print("✓ EXPERIMENT COMPLETE")
    print("=" * 70)
    print("\nKey Questions Answered:")
    print("1. Does using all years improve accuracy?")
    print("2. Can we reduce data collection by using alternate years?")
    print("3. Do recent years predict better than early years?")
    print("4. What's the optimal temporal sampling strategy?")
