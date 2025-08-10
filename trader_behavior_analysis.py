"""
Trader Behavior Analysis - Market Sentiment Correlation Study
============================================================

This script analyzes the relationship between trader performance and market sentiment
using Bitcoin Fear & Greed Index data and historical trader data from Hyperliquid.

Author: Data Science Candidate
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TraderBehaviorAnalyzer:
    def __init__(self, fear_greed_path, historical_data_path):
        """
        Initialize the analyzer with data paths.
        
        Args:
            fear_greed_path (str): Path to fear/greed index CSV
            historical_data_path (str): Path to historical trader data CSV
        """
        self.fear_greed_path = fear_greed_path
        self.historical_data_path = historical_data_path
        self.fear_greed_df = None
        self.trader_df = None
        self.merged_df = None
        
    def load_data(self):
        """Load and preprocess both datasets."""
        print("Loading Fear & Greed Index data...")
        self.fear_greed_df = pd.read_csv(self.fear_greed_path)
        
        print("Loading Historical Trader Data...")
        self.trader_df = pd.read_csv(self.historical_data_path)
        
        print("Data loading completed!")
        print(f"Fear & Greed data shape: {self.fear_greed_df.shape}")
        print(f"Trader data shape: {self.trader_df.shape}")
        
    def preprocess_fear_greed_data(self):
        """Preprocess the fear and greed index data."""
        print("\nPreprocessing Fear & Greed Index data...")
        
        # Convert timestamp to datetime
        self.fear_greed_df['date'] = pd.to_datetime(self.fear_greed_df['date'])
        
        # Create sentiment categories
        self.fear_greed_df['sentiment_category'] = pd.cut(
            self.fear_greed_df['value'],
            bins=[0, 25, 45, 55, 75, 100],
            labels=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
        )
        
        # Add sentiment score (normalized 0-1)
        self.fear_greed_df['sentiment_score'] = self.fear_greed_df['value'] / 100
        
        print("Fear & Greed data preprocessing completed!")
        print(f"Date range: {self.fear_greed_df['date'].min()} to {self.fear_greed_df['date'].max()}")
        
    def preprocess_trader_data(self):
        """Preprocess the historical trader data."""
        print("\nPreprocessing Historical Trader Data...")
        
        # Convert timestamp columns to datetime
        self.trader_df['Timestamp'] = pd.to_datetime(self.trader_df['Timestamp'], unit='s')
        self.trader_df['Timestamp IST'] = pd.to_datetime(self.trader_df['Timestamp IST'], format='%m-%d-%Y %H:%M')
        
        # Convert numeric columns
        numeric_columns = ['Execution Price', 'Size Tokens', 'Size USD', 'Start Position', 'Closed PnL', 'Fee']
        for col in numeric_columns:
            if col in self.trader_df.columns:
                self.trader_df[col] = pd.to_numeric(self.trader_df[col], errors='coerce')
        
        # Create derived features
        self.trader_df['Trade_Value'] = self.trader_df['Size USD'].abs()
        self.trader_df['Is_Buy'] = (self.trader_df['Side'] == 'BUY').astype(int)
        self.trader_df['Is_Sell'] = (self.trader_df['Side'] == 'SELL').astype(int)
        
        # Calculate daily metrics per account
        self.trader_df['Date'] = self.trader_df['Timestamp'].dt.date
        
        print("Trader data preprocessing completed!")
        print(f"Date range: {self.trader_df['Timestamp'].min()} to {self.trader_df['Timestamp'].max()}")
        print(f"Number of unique accounts: {self.trader_df['Account'].nunique()}")
        
    def merge_datasets(self):
        """Merge fear/greed data with trader data based on date."""
        print("\nMerging datasets...")
        
        # Create date column in trader data for merging
        self.trader_df['date'] = pd.to_datetime(self.trader_df['Date'])
        
        # Merge on date
        self.merged_df = self.trader_df.merge(
            self.fear_greed_df[['date', 'value', 'classification', 'sentiment_category', 'sentiment_score']],
            on='date',
            how='left'
        )
        
        print(f"Merged dataset shape: {self.merged_df.shape}")
        print(f"Records with sentiment data: {self.merged_df['sentiment_score'].notna().sum()}")
        
    def analyze_sentiment_distribution(self):
        """Analyze the distribution of market sentiment over time."""
        print("\n=== Market Sentiment Analysis ===")
        
        # Sentiment distribution over time
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Sentiment value over time
        axes[0, 0].plot(self.fear_greed_df['date'], self.fear_greed_df['value'], alpha=0.7)
        axes[0, 0].set_title('Fear & Greed Index Over Time')
        axes[0, 0].set_ylabel('Index Value')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Sentiment classification distribution
        sentiment_counts = self.fear_greed_df['sentiment_category'].value_counts()
        axes[0, 1].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%')
        axes[0, 1].set_title('Distribution of Market Sentiment')
        
        # Monthly sentiment trends
        monthly_sentiment = self.fear_greed_df.set_index('date')['value'].resample('M').mean()
        axes[1, 0].plot(monthly_sentiment.index, monthly_sentiment.values, marker='o')
        axes[1, 0].set_title('Monthly Average Sentiment')
        axes[1, 0].set_ylabel('Average Index Value')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Sentiment value distribution
        axes[1, 1].hist(self.fear_greed_df['value'], bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Distribution of Sentiment Values')
        axes[1, 1].set_xlabel('Index Value')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('sentiment_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_trader_behavior(self):
        """Analyze trader behavior patterns."""
        print("\n=== Trader Behavior Analysis ===")
        
        # Daily trading activity
        daily_activity = self.trader_df.groupby('Date').agg({
            'Account': 'nunique',
            'Trade_Value': 'sum',
            'Closed PnL': 'sum',
            'Size USD': 'count'
        }).rename(columns={
            'Account': 'Unique_Traders',
            'Size USD': 'Total_Trades',
            'Trade_Value': 'Total_Volume',
            'Closed PnL': 'Total_PnL'
        })
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Daily trading volume
        axes[0, 0].plot(daily_activity.index, daily_activity['Total_Volume'], alpha=0.7)
        axes[0, 0].set_title('Daily Trading Volume')
        axes[0, 0].set_ylabel('Volume (USD)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Daily PnL
        axes[0, 1].plot(daily_activity.index, daily_activity['Total_PnL'], alpha=0.7, color='green')
        axes[0, 1].set_title('Daily Total PnL')
        axes[0, 1].set_ylabel('PnL (USD)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Number of unique traders per day
        axes[1, 0].plot(daily_activity.index, daily_activity['Unique_Traders'], alpha=0.7, color='orange')
        axes[1, 0].set_title('Daily Unique Traders')
        axes[1, 0].set_ylabel('Number of Traders')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Total trades per day
        axes[1, 1].plot(daily_activity.index, daily_activity['Total_Trades'], alpha=0.7, color='red')
        axes[1, 1].set_title('Daily Total Trades')
        axes[1, 1].set_ylabel('Number of Trades')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('trader_behavior_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_sentiment_trading_correlation(self):
        """Analyze correlation between market sentiment and trading behavior."""
        print("\n=== Sentiment-Trading Correlation Analysis ===")
        
        # Group by date and sentiment
        daily_sentiment_trading = self.merged_df.groupby(['date', 'sentiment_category']).agg({
            'Trade_Value': 'sum',
            'Closed PnL': 'sum',
            'Size USD': 'count',
            'Account': 'nunique'
        }).reset_index()
        
        # Correlation analysis
        sentiment_trading_corr = daily_sentiment_trading.groupby('sentiment_category').agg({
            'Trade_Value': 'mean',
            'Closed PnL': 'mean',
            'Size USD': 'mean',
            'Account': 'mean'
        }).round(2)
        
        print("\nAverage Trading Metrics by Sentiment Category:")
        print(sentiment_trading_corr)
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Trading volume by sentiment
        sentiment_volume = daily_sentiment_trading.groupby('sentiment_category')['Trade_Value'].mean()
        axes[0, 0].bar(sentiment_volume.index, sentiment_volume.values, alpha=0.7)
        axes[0, 0].set_title('Average Trading Volume by Sentiment')
        axes[0, 0].set_ylabel('Average Volume (USD)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # PnL by sentiment
        sentiment_pnl = daily_sentiment_trading.groupby('sentiment_category')['Closed PnL'].mean()
        colors = ['red' if x < 0 else 'green' for x in sentiment_pnl.values]
        axes[0, 1].bar(sentiment_pnl.index, sentiment_pnl.values, color=colors, alpha=0.7)
        axes[0, 1].set_title('Average PnL by Sentiment')
        axes[0, 1].set_ylabel('Average PnL (USD)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Number of trades by sentiment
        sentiment_trades = daily_sentiment_trading.groupby('sentiment_category')['Size USD'].mean()
        axes[1, 0].bar(sentiment_trades.index, sentiment_trades.values, alpha=0.7, color='purple')
        axes[1, 0].set_title('Average Number of Trades by Sentiment')
        axes[1, 0].set_ylabel('Average Number of Trades')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Number of traders by sentiment
        sentiment_traders = daily_sentiment_trading.groupby('sentiment_category')['Account'].mean()
        axes[1, 1].bar(sentiment_traders.index, sentiment_traders.values, alpha=0.7, color='orange')
        axes[1, 1].set_title('Average Number of Traders by Sentiment')
        axes[1, 1].set_ylabel('Average Number of Traders')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('sentiment_trading_correlation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def perform_trader_clustering(self):
        """Perform clustering analysis on traders based on their behavior."""
        print("\n=== Trader Clustering Analysis ===")
        
        # Create trader profiles
        trader_profiles = self.trader_df.groupby('Account').agg({
            'Trade_Value': ['sum', 'mean', 'count'],
            'Closed PnL': ['sum', 'mean'],
            'Is_Buy': 'sum',
            'Is_Sell': 'sum',
            'Fee': 'sum'
        }).round(2)
        
        # Flatten column names
        trader_profiles.columns = ['_'.join(col).strip() for col in trader_profiles.columns]
        trader_profiles = trader_profiles.reset_index()
        
        # Calculate additional metrics
        trader_profiles['Total_Trades'] = trader_profiles['Is_Buy_sum'] + trader_profiles['Is_Sell_sum']
        trader_profiles['Buy_Ratio'] = trader_profiles['Is_Buy_sum'] / trader_profiles['Total_Trades']
        trader_profiles['Avg_Trade_Size'] = trader_profiles['Trade_Value_sum'] / trader_profiles['Total_Trades']
        trader_profiles['Profitability'] = trader_profiles['Closed PnL_sum'] / trader_profiles['Trade_Value_sum']
        
        # Select features for clustering
        features = ['Trade_Value_sum', 'Total_Trades', 'Buy_Ratio', 'Avg_Trade_Size', 'Profitability']
        X = trader_profiles[features].fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=4, random_state=42)
        trader_profiles['Cluster'] = kmeans.fit_predict(X_scaled)
        
        # Analyze clusters
        cluster_analysis = trader_profiles.groupby('Cluster')[features].mean()
        print("\nTrader Clusters Analysis:")
        print(cluster_analysis)
        
        # Visualize clusters
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Scatter plot: Total Volume vs Total Trades
        for cluster in range(4):
            cluster_data = trader_profiles[trader_profiles['Cluster'] == cluster]
            axes[0, 0].scatter(cluster_data['Total_Trades'], cluster_data['Trade_Value_sum'], 
                             alpha=0.6, label=f'Cluster {cluster}')
        axes[0, 0].set_xlabel('Total Trades')
        axes[0, 0].set_ylabel('Total Volume (USD)')
        axes[0, 0].set_title('Trader Clusters: Volume vs Trades')
        axes[0, 0].legend()
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_yscale('log')
        
        # Scatter plot: Buy Ratio vs Profitability
        for cluster in range(4):
            cluster_data = trader_profiles[trader_profiles['Cluster'] == cluster]
            axes[0, 1].scatter(cluster_data['Buy_Ratio'], cluster_data['Profitability'], 
                             alpha=0.6, label=f'Cluster {cluster}')
        axes[0, 1].set_xlabel('Buy Ratio')
        axes[0, 1].set_ylabel('Profitability')
        axes[0, 1].set_title('Trader Clusters: Buy Ratio vs Profitability')
        axes[0, 1].legend()
        
        # Box plot: Total Volume by Cluster
        axes[1, 0].boxplot([trader_profiles[trader_profiles['Cluster'] == i]['Trade_Value_sum'] 
                           for i in range(4)])
        axes[1, 0].set_xlabel('Cluster')
        axes[1, 0].set_ylabel('Total Volume (USD)')
        axes[1, 0].set_title('Volume Distribution by Cluster')
        axes[1, 0].set_yscale('log')
        
        # Box plot: Profitability by Cluster
        axes[1, 1].boxplot([trader_profiles[trader_profiles['Cluster'] == i]['Profitability'] 
                           for i in range(4)])
        axes[1, 1].set_xlabel('Cluster')
        axes[1, 1].set_ylabel('Profitability')
        axes[1, 1].set_title('Profitability Distribution by Cluster')
        
        plt.tight_layout()
        plt.savefig('trader_clustering.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return trader_profiles
        
    def generate_insights_report(self):
        """Generate comprehensive insights report."""
        print("\n" + "="*60)
        print("COMPREHENSIVE TRADER BEHAVIOR INSIGHTS REPORT")
        print("="*60)
        
        # Key statistics
        print(f"\n📊 DATASET OVERVIEW:")
        print(f"   • Fear & Greed Index records: {len(self.fear_greed_df):,}")
        print(f"   • Historical trader records: {len(self.trader_df):,}")
        print(f"   • Unique traders: {self.trader_df['Account'].nunique():,}")
        print(f"   • Date range: {self.fear_greed_df['date'].min().strftime('%Y-%m-%d')} to {self.fear_greed_df['date'].max().strftime('%Y-%m-%d')}")
        
        # Sentiment analysis
        print(f"\n📈 MARKET SENTIMENT INSIGHTS:")
        sentiment_summary = self.fear_greed_df['sentiment_category'].value_counts()
        for category, count in sentiment_summary.items():
            percentage = (count / len(self.fear_greed_df)) * 100
            print(f"   • {category}: {count:,} days ({percentage:.1f}%)")
        
        # Trading behavior insights
        print(f"\n💰 TRADING BEHAVIOR INSIGHTS:")
        total_volume = self.trader_df['Trade_Value'].sum()
        total_pnl = self.trader_df['Closed PnL'].sum()
        avg_trade_size = self.trader_df['Trade_Value'].mean()
        
        print(f"   • Total trading volume: ${total_volume:,.2f}")
        print(f"   • Total PnL: ${total_pnl:,.2f}")
        print(f"   • Average trade size: ${avg_trade_size:,.2f}")
        print(f"   • Buy/Sell ratio: {self.trader_df['Is_Buy'].sum() / self.trader_df['Is_Sell'].sum():.2f}")
        
        # Sentiment-trading correlation insights
        print(f"\n🔗 SENTIMENT-TRADING CORRELATION INSIGHTS:")
        if self.merged_df is not None:
            sentiment_trading = self.merged_df.groupby('sentiment_category').agg({
                'Trade_Value': 'mean',
                'Closed PnL': 'mean',
                'Size USD': 'count'
            }).round(2)
            
            print("   Average metrics by sentiment category:")
            for category in sentiment_trading.index:
                volume = sentiment_trading.loc[category, 'Trade_Value']
                pnl = sentiment_trading.loc[category, 'Closed PnL']
                trades = sentiment_trading.loc[category, 'Size USD']
                print(f"     • {category}: Volume=${volume:,.0f}, PnL=${pnl:,.0f}, Trades={trades:.0f}")
        
        # Strategic recommendations
        print(f"\n🎯 STRATEGIC RECOMMENDATIONS:")
        print("   1. Market Timing: Consider sentiment-based entry/exit strategies")
        print("   2. Risk Management: Adjust position sizes based on market sentiment")
        print("   3. Trader Segmentation: Develop targeted strategies for different trader clusters")
        print("   4. Sentiment Monitoring: Implement real-time sentiment tracking")
        print("   5. Performance Optimization: Focus on high-performing sentiment conditions")
        
        print(f"\n" + "="*60)
        print("REPORT COMPLETED")
        print("="*60)
        
    def run_complete_analysis(self):
        """Run the complete analysis pipeline."""
        print("🚀 Starting Trader Behavior Analysis Pipeline...")
        
        # Load and preprocess data
        self.load_data()
        self.preprocess_fear_greed_data()
        self.preprocess_trader_data()
        self.merge_datasets()
        
        # Perform analyses
        self.analyze_sentiment_distribution()
        self.analyze_trader_behavior()
        self.analyze_sentiment_trading_correlation()
        trader_profiles = self.perform_trader_clustering()
        
        # Generate insights
        self.generate_insights_report()
        
        print("\n✅ Analysis completed! Check the generated visualizations and insights.")
        
        return trader_profiles

if __name__ == "__main__":
    # Initialize analyzer
    analyzer = TraderBehaviorAnalyzer(
        fear_greed_path='fear_greed_index.csv',
        historical_data_path='historical_data.csv'
    )
    
    # Run complete analysis
    trader_profiles = analyzer.run_complete_analysis()
