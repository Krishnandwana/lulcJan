"""
Feature Selection for LULC Prediction
Uses best year combination from temporal sampling experiment
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression, RFE
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

def load_data_for_index(df, idx, train_years, target_year):
    """Load and prepare data for one index."""
    # Get year columns
    year_cols = [f"{idx}_{year}" for year in train_years if f"{idx}_{year}" in df.columns]
    target_col = f"{idx}_{target_year}"
    
    if len(year_cols) < 2 or target_col not in df.columns:
        return None, None, None
    
    # Extract values
    X_raw = df[year_cols].values
    y = df[target_col].values
    
    # Add statistical features
    X_mean = np.nanmean(X_raw, axis=1, keepdims=True)
    X_std = np.nanstd(X_raw, axis=1, keepdims=True)
    X_min = np.nanmin(X_raw, axis=1, keepdims=True)
    X_max = np.nanmax(X_raw, axis=1, keepdims=True)
    X_range = X_max - X_min
    
    # Add temporal features
    features = [X_raw, X_mean, X_std, X_min, X_max, X_range]
    feature_names = year_cols.copy()
    feature_names.extend([f"{idx}_mean", f"{idx}_std", f"{idx}_min", f"{idx}_max", f"{idx}_range"])
    
    # Add trend if enough years
    if len(train_years) >= 3:
        trends = []
        for i in range(len(X_raw)):
            vals = X_raw[i]
            if np.all(np.isfinite(vals)):
                trend = np.polyfit(np.arange(len(vals)), vals, 1)[0]
                trends.append(trend)
            else:
                trends.append(np.nan)
        X_trend = np.array(trends).reshape(-1, 1)
        features.append(X_trend)
        feature_names.append(f"{idx}_trend")
    
    X = np.column_stack(features)
    
    # Remove NaN
    valid = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X_clean = X[valid]
    y_clean = y[valid]
    
    # Check validity
    if len(y_clean) < 100 or np.abs(y_clean).max() < 0.01:
        return None, None, None
    
    return X_clean, y_clean, feature_names

def correlation_selection(X, y, feature_names, top_k=10):
    """Select features by correlation."""
    scores = []
    for i in range(X.shape[1]):
        corr = np.abs(np.corrcoef(X[:, i], y)[0, 1])
        scores.append((feature_names[i], corr))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [f[0] for f in scores[:top_k]]

def importance_selection(X, y, feature_names, top_k=10):
    """Select features by Random Forest importance."""
    rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    scores = [(feature_names[i], imp) for i, imp in enumerate(rf.feature_importances_)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return [f[0] for f in scores[:top_k]]

def mutual_info_selection(X, y, feature_names, top_k=10):
    """Select features by mutual information."""
    mi = mutual_info_regression(X, y, random_state=42)
    scores = [(feature_names[i], m) for i, m in enumerate(mi)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return [f[0] for f in scores[:top_k]]

def rfe_selection(X, y, feature_names, n_features=10):
    """Select features by RFE."""
    rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    rfe = RFE(estimator=rf, n_features_to_select=min(n_features, X.shape[1]))
    rfe.fit(X, y)
    return [feature_names[i] for i in range(len(feature_names)) if rfe.support_[i]]

def lasso_selection(X, y, feature_names, top_k=10):
    """Select features by Lasso."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso = LassoCV(cv=3, random_state=42, n_jobs=-1, max_iter=1000)
    lasso.fit(X_scaled, y)
    scores = [(feature_names[i], abs(c)) for i, c in enumerate(lasso.coef_)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return [f[0] for f in scores[:top_k] if f[1] > 0]

def consensus_selection(methods_results, top_n=8):
    """Select features by consensus voting."""
    all_features = []
    for features in methods_results.values():
        all_features.extend(features)
    counts = Counter(all_features)
    return [f[0] for f in counts.most_common(top_n)]

if __name__ == "__main__":
    print("=" * 70)
    print("FEATURE SELECTION FOR LULC PREDICTION")
    print("=" * 70)
    print("Using best year combination to predict 2023")
    print("=" * 70 + "\n")
    
    # Load data
    print("Loading data...")
    df = pd.read_csv('../merged_ordered_data.csv', nrows=50000)
    print(f"Loaded: {df.shape}\n")
    
    # Define parameters
    indices = ['NDVI', 'NDWI', 'NDBI', 'BAEI', 'MI', 'UI']
    train_years = [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022]  # Use all years
    target_year = 2023
    
    all_results = []
    
    for idx in indices:
        print(f"\n{'=' * 70}")
        print(f"PROCESSING: {idx}")
        print('=' * 70)
        
        # Load data
        X, y, feature_names = load_data_for_index(df, idx, train_years, target_year)
        
        if X is None:
            print(f"  ⚠ Insufficient data, skipping")
            continue
        
        print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        print(f"Feature names: {', '.join(feature_names)}\n")
        
        # Apply selection methods
        methods_results = {}
        
        print("1. Correlation Analysis...")
        top_corr = correlation_selection(X, y, feature_names, top_k=10)
        methods_results['correlation'] = top_corr
        print(f"   Selected: {', '.join(top_corr[:5])}...")
        
        print("2. Feature Importance...")
        top_importance = importance_selection(X, y, feature_names, top_k=10)
        methods_results['importance'] = top_importance
        print(f"   Selected: {', '.join(top_importance[:5])}...")
        
        print("3. Mutual Information...")
        top_mi = mutual_info_selection(X, y, feature_names, top_k=10)
        methods_results['mi'] = top_mi
        print(f"   Selected: {', '.join(top_mi[:5])}...")
        
        print("4. RFE...")
        top_rfe = rfe_selection(X, y, feature_names, n_features=10)
        methods_results['rfe'] = top_rfe
        print(f"   Selected: {', '.join(top_rfe[:5])}...")
        
        print("5. Lasso...")
        top_lasso = lasso_selection(X, y, feature_names, top_k=10)
        methods_results['lasso'] = top_lasso
        print(f"   Selected: {', '.join(top_lasso[:5])}...")
        
        # Consensus
        print("\n6. Consensus Voting...")
        consensus = consensus_selection(methods_results, top_n=8)
        methods_results['consensus'] = consensus
        print(f"   Final selection: {', '.join(consensus)}")
        
        # Save results for this index
        for method, features in methods_results.items():
            all_results.append({
                'Index': idx,
                'Method': method,
                'Num_Features': len(features),
                'Selected_Features': ', '.join(features)
            })
        
        print(f"\n✓ Completed {idx}")
    
    # Save all results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('feature_selection_results.csv', index=False)
    print(f"\n{'=' * 70}")
    print("✓ Feature selection complete!")
    print(f"✓ Saved: feature_selection_results.csv")
    print('=' * 70)
    
    # Print summary
    print("\n\nSUMMARY - CONSENSUS FEATURES BY INDEX:")
    print("-" * 70)
    consensus_df = results_df[results_df['Method'] == 'consensus']
    for _, row in consensus_df.iterrows():
        print(f"\n{row['Index']} ({row['Num_Features']} features):")
        print(f"  {row['Selected_Features']}")
