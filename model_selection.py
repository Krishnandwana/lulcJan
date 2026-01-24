"""
Model Selection - Compare different ML algorithms
Using selected features to predict 2020
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
import warnings
warnings.filterwarnings('ignore')

def load_data_for_index(df, idx, train_years, target_year, selected_features):
    """Load data with selected features only."""
    # Extract feature columns
    feature_cols = []
    for feat in selected_features.split(', '):
        if feat in df.columns:
            feature_cols.append(feat)
    
    target_col = f"{idx}_{target_year}"
    
    if len(feature_cols) < 2 or target_col not in df.columns:
        return None, None
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Remove NaN
    valid = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X_clean = X[valid]
    y_clean = y[valid]
    
    if len(y_clean) < 100 or np.abs(y_clean).max() < 0.01:
        return None, None
    
    return X_clean, y_clean

def get_models():
    """Define all models to test."""
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.01, max_iter=2000),
        'ElasticNet': ElasticNet(alpha=0.01, max_iter=2000),
        'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        'Extra Trees': ExtraTreesRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
        'AdaBoost': AdaBoostRegressor(n_estimators=100, random_state=42),
        'KNN': KNeighborsRegressor(n_neighbors=5),
        'SVR': SVR(kernel='rbf', C=1.0),
        'MLP': MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
    }
    
    if HAS_XGBOOST:
        models['XGBoost'] = XGBRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    
    return models

def evaluate_model(model, X, y, cv=5):
    """Evaluate model with cross-validation."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)
    
    r2_scores = cross_val_score(model, X_scaled, y, cv=kfold, scoring='r2', n_jobs=-1)
    mae_scores = -cross_val_score(model, X_scaled, y, cv=kfold, scoring='neg_mean_absolute_error', n_jobs=-1)
    rmse_scores = np.sqrt(-cross_val_score(model, X_scaled, y, cv=kfold, scoring='neg_mean_squared_error', n_jobs=-1))
    
    return {
        'R2_mean': r2_scores.mean(),
        'R2_std': r2_scores.std(),
        'MAE_mean': mae_scores.mean(),
        'RMSE_mean': rmse_scores.mean()
    }

if __name__ == "__main__":
    print("=" * 70)
    print("MODEL SELECTION FOR LULC PREDICTION")
    print("=" * 70)
    print("Predicting 2023 with selected features from feature_selection.py")
    print("=" * 70 + "\n")
    
    # Load feature selection results
    print("Loading feature selection results...")
    feature_results = pd.read_csv('feature_selection_results.csv')
    consensus_features = feature_results[feature_results['Method'] == 'consensus']
    
    # Load data
    print("Loading data...")
    df = pd.read_csv('../merged_ordered_data.csv', nrows=50000)
    print(f"Loaded: {df.shape}\n")
    
    # Define parameters
    target_year = 2023
    models = get_models()
    
    all_results = []
    best_models_summary = []
    
    for _, row in consensus_features.iterrows():
        idx = row['Index']
        selected_features = row['Selected_Features']
        
        print(f"\n{'=' * 70}")
        print(f"EVALUATING MODELS FOR: {idx}")
        print('=' * 70)
        print(f"Selected features: {selected_features}\n")
        
        # Load data
        X, y = load_data_for_index(df, idx, None, target_year, selected_features)
        
        if X is None:
            print(f"  ⚠ Insufficient data, skipping")
            continue
        
        print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}\n")
        print("Testing models (5-fold CV):")
        print("-" * 70)
        
        best_r2 = -np.inf
        best_model_name = None
        
        for model_name, model in models.items():
            try:
                print(f"  {model_name:20s}...", end='', flush=True)
                scores = evaluate_model(model, X, y, cv=5)
                
                result = {
                    'Index': idx,
                    'Model': model_name,
                    'R2_mean': scores['R2_mean'],
                    'R2_std': scores['R2_std'],
                    'MAE_mean': scores['MAE_mean'],
                    'RMSE_mean': scores['RMSE_mean']
                }
                all_results.append(result)
                
                print(f" R²={scores['R2_mean']:7.4f} ± {scores['R2_std']:.4f}")
                
                if scores['R2_mean'] > best_r2:
                    best_r2 = scores['R2_mean']
                    best_model_name = model_name
                    
            except Exception as e:
                print(f" ✗ Failed: {str(e)[:50]}")
        
        print("-" * 70)
        print(f"✓ Best model: {best_model_name} (R² = {best_r2:.4f})")
        
        best_models_summary.append({
            'Index': idx,
            'Best_Model': best_model_name,
            'R2': best_r2
        })
    
    # Save results
    print(f"\n{'=' * 70}")
    print("SAVING RESULTS")
    print('=' * 70)
    
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(['Index', 'R2_mean'], ascending=[True, False])
    results_df.to_csv('model_selection_results.csv', index=False)
    print(f"✓ Saved: model_selection_results.csv ({len(results_df)} rows)")
    
    best_df = pd.DataFrame(best_models_summary)
    best_df.to_csv('model_selection_best.csv', index=False)
    print(f"✓ Saved: model_selection_best.csv ({len(best_df)} rows)")
    
    # Print summary
    print(f"\n{'=' * 70}")
    print("SUMMARY - BEST MODELS BY INDEX")
    print('=' * 70)
    
    for idx in best_df['Index']:
        best_row = results_df[results_df['Index'] == idx].iloc[0]
        print(f"\n{idx}:")
        print(f"  Model: {best_row['Model']}")
        print(f"  R² = {best_row['R2_mean']:.4f} ± {best_row['R2_std']:.4f}")
        print(f"  MAE = {best_row['MAE_mean']:.4f}")
        print(f"  RMSE = {best_row['RMSE_mean']:.4f}")
    
    print(f"\n{'=' * 70}")
    avg_r2 = best_df['R2'].mean()
    print(f"Average R² across all indices: {avg_r2:.4f}")
    print(f"Best performing index: {best_df.loc[best_df['R2'].idxmax(), 'Index']} (R² = {best_df['R2'].max():.4f})")
    print(f"Worst performing index: {best_df.loc[best_df['R2'].idxmin(), 'Index']} (R² = {best_df['R2'].min():.4f})")
    print('=' * 70)
