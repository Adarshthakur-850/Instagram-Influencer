from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.eda import perform_eda
from src.modeling import train_and_evaluate
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def main():
    print("Starting Instagram Influencer Analysis Pipeline...")
    print("=" * 50)
    
    # 1. Load Data
    df = load_data()
    
    # 2. Preprocessing
    df = preprocess_data(df)
    
    # 3. Feature Engineering
    df = create_features(df, mode='train')
    
    # 4. EDA
    perform_eda(df)
    
    # 5. Modeling
    train_and_evaluate(df)
    
    print("=" * 50)
    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
