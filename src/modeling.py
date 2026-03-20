import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def train_and_evaluate(df):
    """
    Trains models and predicts engagement rate.
    """
    print("Training models...")
    
    # Select features and target
    features = ['followers_scaled', 'hashtag_count_scaled', 'caption_length_scaled', 'hour', 'weekday_num']
    # If we had one-hot encoded post_type, we would include it here. 
    # For simplicity in this demo, let's keep it numeric/time-based.
    # Let's add One-Hot Encoding for post_type and category for better models
    df_encoded = pd.get_dummies(df, columns=['post_type', 'category'], drop_first=True)
    
    # Update feature list with new dummy columns
    dummy_cols = [c for c in df_encoded.columns if c.startswith('post_type_') or c.startswith('category_')]
    features = features + dummy_cols
    
    X = df_encoded[features]
    y = df_encoded['engagement_rate']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Linear Regression (Baseline)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    
    # 2. Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    
    # Evaluation
    models = {'Linear Regression': (y_pred_lr, lr), 'Random Forest': (y_pred_rf, rf)}
    best_score = -float('inf')
    best_model = None
    
    print("\nModel Evaluation:")
    print("-" * 30)
    for name, (pred, model) in models.items():
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        
        print(f"Model: {name}")
        print(f"  MAE: {mae:.6f}")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  R2 Score: {r2:.6f}")
        print("-" * 30)
        
        if r2 > best_score:
            best_score = r2
            best_model = model
            
            
    # Save best model and feature names
    os.makedirs('models', exist_ok=True)
    if best_model:
        model_path = 'models/best_engagement_model.pkl'
        joblib.dump(best_model, model_path)
        
        # Save feature column names ensures alignment during prediction
        feature_names_path = 'models/model_features.pkl'
        joblib.dump(X.columns.tolist(), feature_names_path)
        
        print(f"Best model saved to {model_path} with R2: {best_score:.6f}")
        print(f"Feature names saved to {feature_names_path}")
