import streamlit as st
import pandas as pd
import joblib
import pandas as pd
import datetime
import os
from src.feature_engineering import create_features

# Load model and features
@st.cache_resource
def load_artifacts():
    if not os.path.exists('models/best_engagement_model.pkl'):
        return None, None
    model = joblib.load('models/best_engagement_model.pkl')
    features = joblib.load('models/model_features.pkl')
    return model, features

def main():
    st.set_page_config(page_title="Instagram Influencer Analysis", layout="wide")
    
    st.title("📸 Instagram Engagement Predictor")
    st.markdown("Enter post details below to predict the engagement rate.")
    
    model, model_features = load_artifacts()
    
    if model is None:
        st.error("Model not found! Please run `python main.py` first to train the model.")
        return
    
    # Sidebar for inputs
    with st.sidebar:
        st.header("Post Details")
        followers = st.number_input("Followers Count", min_value=0, value=10000, step=100)
        caption = st.text_area("Caption", "Enter your caption here...")
        hashtags = st.text_area("Hashtags", "#example #instagram")
        post_type = st.selectbox("Post Type", ["image", "video", "reel"])
        category = st.selectbox("Category", ['Fashion', 'Tech', 'Food', 'Travel', 'Fitness', 'Lifestyle'])
        
        post_date = st.date_input("Post Date", datetime.date.today())
        post_time = st.time_input("Post Time", datetime.datetime.now().time())
        
        predict_btn = st.button("Predict Engagement", type="primary")

    if predict_btn:
        # Create a dataframe from input
        combined_time = pd.Timestamp.combine(post_date, post_time)
        
        input_data = {
            'followers': [followers],
            'caption': [caption],
            'hashtags': [hashtags],
            'post_type': [post_type],
            'category': [category],
            'post_time': [combined_time],
            'likes': [0], # Dummy for feature eng
            'comments': [0] # Dummy for feature eng
        }
        
        df = pd.DataFrame(input_data)
        
        # Preprocess / Feature Engineering
        try:
            df_processed = create_features(df, mode='predict')
        except FileNotFoundError:
            st.error("Scaler model not found! Please run 'main.py' first.")
            return

        # Prepare features for model (One-Hot Encoding handling)
        # 1. Dummify input
        df_encoded = pd.get_dummies(df_processed, columns=['post_type', 'category'], drop_first=False) # Note: modeling used drop_first=True, we have to match cols manually
        
        # 2. Align to training columns
        # Create a df with 0s for missing cols
        df_final = pd.DataFrame(0, index=[0], columns=model_features)
        
        # Fill in available columns
        for col in df_final.columns:
            if col in df_encoded.columns:
                df_final[col] = df_encoded[col]
            else:
                # Handle specific prefix matching if needed, or rely on exact names from get_dummies
                # If 'post_type_video' was dropped during training (drop_first), it won't be in model_features.
                # If we have it here, we just ignore it.
                pass
                
        # Make Prediction
        prediction = model.predict(df_final)[0]
        
        # Display Result
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Predicted Engagement Rate")
            st.metric(label="Engagement Rate", value=f"{prediction:.4f}")
            
        with col2:
            st.write("### Input Summary")
            st.json({
                "Followers": followers,
                "Type": post_type,
                "Category": category,
                "Date": str(post_date),
                "Time": str(post_time)
            })

if __name__ == "__main__":
    main()
