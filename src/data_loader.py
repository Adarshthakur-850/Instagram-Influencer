import pandas as pd
import numpy as np
from faker import Faker
import random
import os

def load_data(filepath=None, num_samples=1000):
    """
    Loads data from CSV or generates synthetic data if no filepath is provided.
    """
    if filepath and os.path.exists(filepath):
        print(f"Loading data from {filepath}...")
        return pd.read_csv(filepath)
    
    print("Generating synthetic Instagram data...")
    fake = Faker()
    data = []
    categories = ['Fashion', 'Tech', 'Food', 'Travel', 'Fitness', 'Lifestyle']
    post_types = ['image', 'video', 'reel']
    
    for _ in range(num_samples):
        post_id = fake.uuid4()
        caption = fake.sentence()
        post_type = random.choice(post_types)
        hashtags = [f"#{fake.word()}" for _ in range(random.randint(1, 10))]
        likes = random.randint(10, 50000)
        comments = random.randint(0, 5000)
        followers = random.randint(1000, 1000000)
        post_time = fake.date_time_this_year()
        category = random.choice(categories)
        
        data.append({
            'post_id': post_id,
            'caption': caption,
            'post_type': post_type,
            'hashtags': " ".join(hashtags),
            'likes': likes,
            'comments': comments,
            'followers': followers,
            'post_time': post_time,
            'category': category
        })
        
    df = pd.DataFrame(data)
    
    # Save raw data for reference
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/raw_data.csv', index=False)
    print("Synthetic data generated and saved to 'data/raw_data.csv'.")
    return df
