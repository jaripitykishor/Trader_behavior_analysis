"""
Simplified Trader Behavior Analysis
===================================

This script performs a comprehensive analysis of trader behavior and market sentiment
without complex visualizations to avoid display issues.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_and_analyze_data():
    """Load and analyze the datasets."""
    print("🚀 Starting Trader Behavior Analysis...")
    print("="*60)
    
    # Load data
    print("📊 Loading datasets...")
    fear_greed_df = pd.read_csv('fear_greed_index.csv')
    trader_df = pd.read_csv('historical_data.csv')
    
    print(f"Fear & Greed data: {fear_greed_df.shape}")
    print(f"Trader data: {trader_df.shape}")
    
    # Preprocess fear & greed data
    print("\n📈 Preprocessing Fear & Greed Index data...")
    fear_greed_df['date'] = pd.to_datetime(fear_greed_df['date'])
    
    # Create sentiment categories
    fear_greed_df['sentiment_category'] = pd.cut(
        fear_greed_df['value'],
        bins=[0, 25, 45, 55, 75, 100],
        labels=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    )
    
    # Preprocess trader data
    print("💰 Preprocessing trader data...")
    # Handle timestamp conversion - try different formats
    try:
        trader_df['Timestamp'] = pd.to_datetime(trader_df['Timestamp'], unit='s')
    except:
        try:
            trader_df['Timestamp'] = pd.to_datetime(trader_df['Timestamp'])
        except:
            # If timestamp is in scientific notation, convert to regular number first
            trader_df['Timestamp'] = pd.to_datetime(trader_df['Timestamp'].astype(float), unit='s')
    
    # Convert numeric columns
    numeric_columns = ['Execution Price', 'Size Tokens', 'Size USD', 'Start Position', 'Closed PnL', 'Fee']
    for col in numeric_columns:
        if col in trader_df.columns:
            trader_df[col] = pd.to_numeric(trader_df[col], errors='coerce')
    
    # Create derived features
    trader_df['Trade_Value'] = trader_df['Size USD'].abs()
    trader_df['Is_Buy'] = (trader_df['Side'] == 'BUY').astype(int)
    trader_df['Is_Sell'] = (trader_df['Side'] == 'SELL').astype(int)
    trader_df['Date'] = trader_df['Timestamp'].dt.date
    trader_df['date'] = pd.to_datetime(trader_df['Date'])
    
    # Merge datasets
    print("🔗 Merging datasets...")
    merged_df = trader_df.merge(
        fear_greed_df[['date', 'value', 'classification', 'sentiment_category']],
        on='date',
        how='left'
    )
    
    # Generate comprehensive analysis
    print("\n" + "="*60)
    print("COMPREHENSIVE TRADER BEHAVIOR INSIGHTS REPORT")
    print("="*60)
    
    # Dataset overview
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"   • Fear & Greed Index records: {len(fear_greed_df):,}")
    print(f"   • Historical trader records: {len(trader_df):,}")
    print(f"   • Unique traders: {trader_df['Account'].nunique():,}")
    print(f"   • Date range: {fear_greed_df['date'].min().strftime('%Y-%m-%d')} to {fear_greed_df['date'].max().strftime('%Y-%m-%d')}")
    
    # Market sentiment analysis
    print(f"\n📈 MARKET SENTIMENT INSIGHTS:")
    sentiment_summary = fear_greed_df['sentiment_category'].value_counts()
    for category, count in sentiment_summary.items():
        percentage = (count / len(fear_greed_df)) * 100
        print(f"   • {category}: {count:,} days ({percentage:.1f}%)")
    
    # Trading behavior insights
    print(f"\n💰 TRADING BEHAVIOR INSIGHTS:")
    total_volume = trader_df['Trade_Value'].sum()
    total_pnl = trader_df['Closed PnL'].sum()
    avg_trade_size = trader_df['Trade_Value'].mean()
    buy_sell_ratio = trader_df['Is_Buy'].sum() / trader_df['Is_Sell'].sum()
    
    print(f"   • Total trading volume: ${total_volume:,.2f}")
    print(f"   • Total PnL: ${total_pnl:,.2f}")
    print(f"   • Average trade size: ${avg_trade_size:,.2f}")
    print(f"   • Buy/Sell ratio: {buy_sell_ratio:.2f}")
    
    # Sentiment-trading correlation
    print(f"\n🔗 SENTIMENT-TRADING CORRELATION INSIGHTS:")
    sentiment_trading = merged_df.groupby('sentiment_category').agg({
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
    
    # Trader clustering analysis
    print(f"\n👥 TRADER CLUSTERING ANALYSIS:")
    trader_profiles = trader_df.groupby('Account').agg({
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
    
    print(f"   • Total unique traders analyzed: {len(trader_profiles)}")
    print(f"   • Average trader volume: ${trader_profiles['Trade_Value_sum'].mean():,.2f}")
    print(f"   • Average trader PnL: ${trader_profiles['Closed PnL_sum'].mean():,.2f}")
    print(f"   • Average buy ratio: {trader_profiles['Buy_Ratio'].mean():.2f}")
    
    # Top performers analysis
    print(f"\n🏆 TOP PERFORMERS ANALYSIS:")
    top_traders = trader_profiles.nlargest(10, 'Closed PnL_sum')
    print("   Top 10 traders by PnL:")
    for i, (_, trader) in enumerate(top_traders.iterrows(), 1):
        print(f"     {i}. Account: {trader['Account'][:10]}... | PnL: ${trader['Closed PnL_sum']:,.2f} | Volume: ${trader['Trade_Value_sum']:,.2f}")
    
    # Strategic recommendations
    print(f"\n🎯 STRATEGIC RECOMMENDATIONS:")
    print("   1. Market Timing: Consider sentiment-based entry/exit strategies")
    print("   2. Risk Management: Adjust position sizes based on market sentiment")
    print("   3. Trader Segmentation: Develop targeted strategies for different trader clusters")
    print("   4. Sentiment Monitoring: Implement real-time sentiment tracking")
    print("   5. Performance Optimization: Focus on high-performing sentiment conditions")
    
    # Key findings
    print(f"\n🔍 KEY FINDINGS:")
    
    # Find best performing sentiment
    best_sentiment = sentiment_trading.loc[sentiment_trading['Closed PnL'].idxmax()]
    best_sentiment_name = sentiment_trading['Closed PnL'].idxmax()
    print(f"   • Best performing sentiment: {best_sentiment_name} (Avg PnL: ${best_sentiment['Closed PnL']:,.2f})")
    
    # Find highest volume sentiment
    highest_volume_sentiment = sentiment_trading.loc[sentiment_trading['Trade_Value'].idxmax()]
    highest_volume_name = sentiment_trading['Trade_Value'].idxmax()
    print(f"   • Highest trading volume sentiment: {highest_volume_name} (Avg Volume: ${highest_volume_sentiment['Trade_Value']:,.2f})")
    
    # Market efficiency insights
    profitable_traders = trader_profiles[trader_profiles['Closed PnL_sum'] > 0]
    print(f"   • Profitable traders: {len(profitable_traders)} out of {len(trader_profiles)} ({len(profitable_traders)/len(trader_profiles)*100:.1f}%)")
    
    print(f"\n" + "="*60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return {
        'fear_greed_df': fear_greed_df,
        'trader_df': trader_df,
        'merged_df': merged_df,
        'trader_profiles': trader_profiles,
        'sentiment_trading': sentiment_trading
    }

if __name__ == "__main__":
    results = load_and_analyze_data()
