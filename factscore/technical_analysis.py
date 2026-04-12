import ta
from ta.trend import SMAIndicator, EMAIndicator, MACD, ADXIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator, AccDistIndexIndicator
from typing import Dict, List
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from technical_insights import TechnicalInsight, SMAInsight, SupportResistanceInsight, MACDInsight, \
    RSIInsight, BollingerBandInsight, HighLowInsight, ReturnInsight, RateOfChangeInsight

class TechnicalAnalyzer:
    """Technical analysis class using ta package"""
    
    def __init__(self, data: pd.DataFrame, product: str):
        """
        Initialize with OHLCV DataFrame
        
        Args:
            data: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
        """
        self.data = data
        self.product = product
        
        self.df_indicators = None  # Will store calculated indicators
        self.insights = []

        # Define standard periods
        self.periods = {
            'short_term': 20,
            'medium_term': 50,
            'long_term': 200,
            'macd': {'short': 12, 'long': 26, 'signal': 9},
            'rsi': 14,
            'bollinger': 20,
            'adx': 14,
            'volatility_window': 20,
            'trend_windows': {'short': 20, 'medium': 50, 'long': 200},
            'high_low_lookback': {'short': 20, 'medium': 50, 'long': 252},
            'support_resistance_lookback': 126,
            'return_periods': [1, 5, 20, 60, 252],
            'price_levels_significance': 0.02,
            'atr': 14
        }

    def _calculate_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate trend-related indicators"""
        # Moving Averages
        for period in [self.periods['short_term'], 
                      self.periods['medium_term'], 
                      self.periods['long_term']]:
            df[f'sma_{period}'] = SMAIndicator(
                close=df['close'], 
                window=period
            ).sma_indicator()
            
            df[f'ema_{period}'] = EMAIndicator(
                close=df['close'], 
                window=period
            ).ema_indicator()
        
        # MACD
        macd = MACD(
            close=df['close'],
            window_slow=self.periods['macd']['long'],
            window_fast=self.periods['macd']['short'],
            window_sign=self.periods['macd']['signal']
        )
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
        
        # ADX
        adx = ADXIndicator(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=self.periods['adx']
        )
        df['adx'] = adx.adx()
        df['adx_pos'] = adx.adx_pos()
        df['adx_neg'] = adx.adx_neg()
        
        return df

    def _calculate_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate momentum indicators"""
        # RSI
        df['rsi'] = RSIIndicator(
            close=df['close'],
            window=self.periods['rsi']
        ).rsi()
        
        # Rate of Change
        for period in [5, 10, 20, 60]:
            df[f'roc_{period}'] = df['close'].pct_change(period) * 100
            
        return df

    def _calculate_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate volatility indicators"""
        # Bollinger Bands
        bollinger = BollingerBands(
            close=df['close'],
            window=self.periods['bollinger']
        )
        df['bb_high'] = bollinger.bollinger_hband()
        df['bb_mid'] = bollinger.bollinger_mavg()
        df['bb_low'] = bollinger.bollinger_lband()
        
        # Historical Volatility
        df['returns'] = df['close'].pct_change()
        df['volatility'] = df['returns'].rolling(
            window=self.periods['volatility_window']
        ).std() * np.sqrt(252)
        
        # True Range
        df['true_range'] = ta.volatility.average_true_range(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=self.periods['atr']
        )
        
        return df

    def _calculate_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate volume indicators"""
        df['obv'] = OnBalanceVolumeIndicator(
            close=df['close'],
            volume=df['volume']
        ).on_balance_volume()
        
        df['adi'] = AccDistIndexIndicator(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            volume=df['volume']
        ).acc_dist_index()
        
        # Volume SMA
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        return df
    
    def _calculate_high_low_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate new highs/lows metrics"""
        for period in self.periods['high_low_lookback'].values():
            # Rolling maximum and minimum
            df[f'rolling_high_{period}'] = df['high'].rolling(window=period).max()
            df[f'rolling_low_{period}'] = df['low'].rolling(window=period).min()
            
            # New highs/lows indicators
            df[f'new_high_{period}'] = (df['high'] > df[f'rolling_high_{period}'].shift(1))
            df[f'new_low_{period}'] = (df['low'] < df[f'rolling_low_{period}'].shift(1))
        
        return df

    def _calculate_support_resistance(self, df: pd.DataFrame) -> Dict[str, List[float]]:
        """Calculate support and resistance levels using price clustering"""
        lookback = self.periods['support_resistance_lookback']
        
        # Get recent data
        recent_data = df.tail(lookback)
        
        # 1. Calculate adaptive band size using ATR
        current_atr = recent_data['true_range'].iloc[-1]

        band_size = current_atr * 0.5  # Half ATR for cluster width
        
        def find_price_clusters(prices: np.array) -> List[float]:
            """
            Find significant price clusters using adaptive band size
            """
            # Sort prices
            sorted_prices = np.sort(prices)
            
            clusters = []
            current_cluster = []
            
            for i, price in enumerate(sorted_prices):
                if not current_cluster:
                    current_cluster = [price]
                    continue
                    
                # Calculate current cluster mean
                cluster_mean = np.mean(current_cluster)
                
                # Compare single price with cluster mean using current band size
                if abs(price - cluster_mean) <= band_size:
                    current_cluster.append(price)
                else:
                    # Evaluate cluster significance
                    if len(current_cluster) >= 5:  # Minimum points for significance
                        clusters.append(np.mean(current_cluster))
                    current_cluster = [price]
            
            # Handle last cluster
            if len(current_cluster) >= 5:
                clusters.append(np.mean(current_cluster))
            
            return sorted(clusters)
        
        # 2. Collect price points with volume
        price_points = np.concatenate([
            recent_data['high'].dropna().values,
            recent_data['low'].dropna().values,
            recent_data['close'].dropna().values
        ])
        
        # 3. Find clusters
        levels = find_price_clusters(price_points)
        
        # 4. Separate levels
        current_price = recent_data['close'].iloc[-1]
        support_levels = [level for level in levels if level < current_price]
        resistance_levels = [level for level in levels if level > current_price]
        
        # 5. Return most recent levels (closest to current price)
        return {
            'support': sorted(support_levels, reverse=True)[:3] if support_levels else [],  # Top 3 support levels
            'resistance': sorted(resistance_levels)[:3] if resistance_levels else []        # Bottom 3 resistance levels
        }

    def _calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate returns over various periods"""
        # Simple returns
        for period in self.periods['return_periods']:
            df[f'return_{period}d'] = df['close'].pct_change(period) * 100
            
        # Accumulated returns (compound)
        df['accumulated_return_ytd'] = df.groupby(df.index.year)['close'].transform(
            lambda x: (x / x.iloc[0] - 1) * 100
        )
        
        # Rolling accumulated returns
        for period in [20, 60, 252]:  # 1M, 3M, 1Y
            df[f'accumulated_return_{period}d'] = (
                df['close'].rolling(period).apply(
                    lambda x: (x[-1] / x[0] - 1) * 100
                )
            )
        
        return df
            
    def calculate_all_indicators(self) -> pd.DataFrame:
        """Calculate all technical indicators"""
        if self.df_indicators is None:
            df = self.data.copy()
            
            df = self._calculate_trend_indicators(df)
            df = self._calculate_momentum_indicators(df)
            df = self._calculate_volatility_indicators(df)
            df = self._calculate_volume_indicators(df)
            df = self._calculate_high_low_metrics(df)
            df = self._calculate_returns(df)
            
            self.df_indicators = df
            
        return self.df_indicators
    
    def get_market_metrics(self, date: datetime) -> Dict[str, float]:
        """
        Calculate market metrics for context determination
        
        Returns:
            Dict with market metrics including volatility, trend strength, etc.
        """
        df = self.calculate_all_indicators()
        current = df.loc[date]
        
        # Trend metrics
        trend_score = 0
        for window in self.periods['trend_windows'].values():
            sma = current[f'sma_{window}']
            trend_score += np.sign(current['close'] - sma)
        trend_score /= len(self.periods['trend_windows'])
        
        # Volatility metrics
        volatility_score = current['volatility']
        volatility_percentile = (
            df['volatility'].rank(pct=True).loc[date]
        )
        
        # Momentum metrics
        momentum_score = (
            (current['rsi'] - 50) / 50 +  # Normalized RSI
            current['macd_diff'] / current['close'] +  # Normalized MACD
            current['roc_20'] / 100  # Normalized RoC
        ) / 3
        
        # Volume metrics
        volume_score = current['volume_ratio']
        
        return {
            'trend_score': trend_score,  # Range: [-1, 1]
            'volatility_score': volatility_score,  # Historical volatility
            'volatility_percentile': volatility_percentile,  # Range: [0, 1]
            'momentum_score': momentum_score,  # Range: roughly [-1, 1]
            'volume_score': volume_score,  # Ratio to average
            'adx': current['adx'],  # Range: [0, 100]
            'rsi': current['rsi']  # Range: [0, 100]
        }
    
    def assign_insight_id(self, product: str, signal_type: str) -> str:
        """Assign standardized insight ID in format <entity>-<signal_type>"""
        clean_product = product.lower().replace('^', '').replace('.', '_').replace(' ', "_")
        insight_id = f"{clean_product}-{signal_type}"
        return insight_id

    def generate_technical_insights(self, timestamp: datetime) -> List[any]:
        """Generate all technical insights for given date"""
        # Calculate indicators
        df_indicators = self.calculate_all_indicators() 

        # Get support and resistance levels
        levels = self._calculate_support_resistance(df_indicators.loc[:timestamp])
        
        # Generate insights
        insights = []
        if timestamp in df_indicators.index:
            insights.extend(SMAInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))
            insights.extend(MACDInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))
            insights.extend(SupportResistanceInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp, levels=levels))
            insights.extend(RSIInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))
            insights.extend(HighLowInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))
            insights.extend(RateOfChangeInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))
            insights.extend(ReturnInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))
            insights.extend(BollingerBandInsight.generate_insights(df=df_indicators, product_identifier=self.product, timestamp=timestamp))

        for insight in insights:
            insight.insight_id = self.assign_insight_id(
                product=self.product,
                signal_type=insight.signal_type
            )
        return insights

    def get_technical_summary(self, timestamp: datetime) -> Dict:
        """Get summary of technical indicators for reporting"""
        df = self.calculate_all_indicators()
        current = df.loc[timestamp]
        
        return {
            'trend': {
                'sma_20': current['sma_20'],
                'sma_50': current['sma_50'],
                'sma_200': current['sma_200'],
                'price_vs_sma20': current['close'] / current['sma_20'] - 1,
                'price_vs_sma50': current['close'] / current['sma_50'] - 1,
                'price_vs_sma200': current['close'] / current['sma_200'] - 1
            },
            'momentum': {
                'rsi': current['rsi'],
                'macd': current['macd'],
                'macd_signal': current['macd_signal'],
                'macd_hist': current['macd_diff']
            },
            'volatility': {
                'bb_position': (current['close'] - current['bb_low']) / 
                              (current['bb_high'] - current['bb_low'])
            },
            'high_low': {
                period: {
                    'new_high': bool(current[f'new_high_{days}']),
                    'new_low': bool(current[f'new_low_{days}']),
                    'distance_to_high': (current['high'] / current[f'rolling_high_{days}'] - 1) * 100,
                    'distance_to_low': (current['low'] / current[f'rolling_low_{days}'] - 1) * 100
                }
                for period, days in self.periods['high_low_lookback'].items()
            },
            'support_resistance': self._calculate_support_resistance(df.loc[:timestamp]),
            'returns': {
                f'{period}d': current[f'return_{period}d']
                for period in self.periods['return_periods']
            },
            'accumulated_returns': {
                'ytd': current['accumulated_return_ytd'],
                '1m': current['accumulated_return_20d'],
                '3m': current['accumulated_return_60d'],
                '1y': current['accumulated_return_252d']
            }
        }

def analyze_technical(ticker_data: pd.DataFrame, report_date: datetime) -> Dict:
    """
    Analyze technical indicators for a given ticker
    
    Args:
        ticker_data: DataFrame with OHLCV data
        report_date: Date to analyze
        
    Returns:
        Dict with technical analysis results
    """
    analyzer = TechnicalAnalyzer(ticker_data)
    insights = analyzer.generate_technical_insights(report_date)
    summary = analyzer.get_technical_summary(report_date)
    
    return {
        'insights': insights,
        'summary': summary
    }

if __name__ == "__main__":
    data = pd.read_csv('data/trial/equity/2023-03-29.csv')
    data = data[data['Symbol']=='^GSPC']
    data['Date'] = pd.to_datetime(data['Date'])
    data.set_index('Date', inplace=True)
    data = data.rename(columns={x:x.lower() for x in data.columns})
    
    # Initialize analyzer
    analyzer = TechnicalAnalyzer(data)
    
    # Get latest insights
    latest_date = data.index[-1]
    insights = analyzer.generate_technical_insights(latest_date)
    
    # Print insights
    for insight in insights:
        print(f"Type: {insight.indicator_type}")
        print(f"Signal: {insight.signal_type}")
        print(f"Description: {insight.description}")
        print(f"Significance: {insight.historical_confidence:.2f}")
        print("---")