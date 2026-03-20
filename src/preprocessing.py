import pandas as pd

def preprocess_data(df):
    """
    Cleans and preprocesses the dataframe.
    """
    print("Preprocessing data...")
    
    # Drop duplicates
    initial_shape = df.shape
    df = df.drop_duplicates(subset=['post_id'])
    print(f"Dropped {initial_shape[0] - df.shape[0]} duplicates.")
    
    # Handle missing values (if any)
    # For synthetic data, this might not be needed, but good practice
    df = df.dropna(subset=['followers', 'likes', 'comments'])
    
    # Convert post_time to datetime
    if 'post_time' in df.columns:
        df['post_time'] = pd.to_datetime(df['post_time'])
        
    return df
