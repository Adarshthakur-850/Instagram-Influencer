import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df):
    """
    Generates and saves exploratory analysis plots.
    """
    print("Performing EDA...")
    os.makedirs('plots', exist_ok=True)
    
    # Set style
    sns.set(style="whitegrid")
    
    # 1. Engagement Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['engagement_rate'], bins=50, kde=True)
    plt.title('Distribution of Engagement Rate')
    plt.savefig('plots/engagement_distribution.png')
    plt.close()
    
    # 2. Engagement by Post Type
    plt.figure(figsize=(10, 6))
    sns.barplot(x='post_type', y='engagement_rate', data=df, estimator='mean', errorbar=None)
    plt.title('Average Engagement Rate by Post Type')
    plt.savefig('plots/engagement_by_type.png')
    plt.close()
    
    # 3. Engagement vs Posting Time (Heatmap)
    # Pivot table for heatmap: Weekday vs Hour
    pivot = df.pivot_table(index='weekday', columns='hour', values='engagement_rate', aggfunc='mean')
    # Sort weekdays correctly
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot = pivot.reindex(days_order)
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, cmap='viridis', annot=False)
    plt.title('Heatmap of Engagement Rate by Day and Hour')
    plt.savefig('plots/engagement_heatmap.png')
    plt.close()
    
    # 4. Hashtag Usage Impact (Scatter)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='hashtag_count', y='engagement_rate', data=df, alpha=0.5)
    plt.title('Engagement Rate vs Hashtag Count')
    plt.savefig('plots/engagement_vs_hashtags.png')
    plt.close()
    
    print("EDA plots saved to 'plots/'.")
