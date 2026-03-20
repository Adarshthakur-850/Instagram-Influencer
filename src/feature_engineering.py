import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

def create_features(df, mode='train'):
    """
    Creates new features for analysis and modeling.
    mode: 'train' (fits and saves scaler) or 'predict' (loads scaler)
    """
    print(f"Engineering features ({mode} mode)...")
    
    # Engagement metrics
    # Avoid division by zero
    if 'likes' in df.columns and 'comments' in df.columns and 'followers' in df.columns:
        df['engagement_rate'] = (df['likes'] + df['comments']) / (df['followers'] + 1)
    
    # Time features
    if 'post_time' in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df['post_time']):
             df['post_time'] = pd.to_datetime(df['post_time'])
        df['hour'] = df['post_time'].dt.hour
        df['weekday'] = df['post_time'].dt.day_name()
        df['weekday_num'] = df['post_time'].dt.weekday  # 0=Monday, 6=Sunday
    
    # Content features
    if 'hashtags' in df.columns:
        df['hashtag_count'] = df['hashtags'].apply(lambda x: len(str(x).split()) if pd.notnull(x) else 0)
    if 'caption' in df.columns:
        df['caption_length'] = df['caption'].apply(lambda x: len(str(x)) if pd.notnull(x) else 0)
    
    # Normalize numerical features for modeling
    num_cols = ['followers', 'hashtag_count', 'caption_length']
    scaler_path = 'models/scaler.pkl'
    os.makedirs('models', exist_ok=True)
    
    # Ensure all columns exist before scaling
    for col in num_cols:
        if col not in df.columns:
            df[col] = 0 # Default if missing in single prediction context
            
    if mode == 'train':
        scaler = MinMaxScaler()
        # Create scaled columns
        scaled_data = scaler.fit_transform(df[num_cols])
        joblib.dump(scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
    else:
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            scaled_data = scaler.transform(df[num_cols])
        else:
            raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run training first.")
            
    for i, col in enumerate(num_cols):
        df[f'{col}_scaled'] = scaled_data[:, i]
        
    return df

