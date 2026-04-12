from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any, Optional, List, Union
import numpy as np
import pandas as pd

@dataclass
class SignalStrength:
    """Base class for signal strength calculations"""
    score: float  # Overall signal strength score [0-1]
    components: Dict[str, float]  # Individual components contributing to score
    metrics: Dict[str, Any]  # Additional metrics used in calculation
    classification: Optional[str]
    
@dataclass
class HistoricalConfidence:
    """Base class for historical historical_confidence calculations"""
    score: float  # Overall confidence score [0-1]
    components: Dict[str, float]  # Individual components contributing to score
    metrics: Dict[str, Any]  # Additional metrics used in calculation

class TechnicalInsight(ABC):
    """Abstract base class for technical analysis insights"""
    
    def __init__(self, 
                 timestamp: datetime,
                 product_identifier: str,
                 price: float,
                 indicator_type: str,
                 signal_type: str,
                 description: str):
        self.timestamp = timestamp
        self.product_identifier = product_identifier
        self.price = price
        self.indicator_type = indicator_type
        self.signal_type = signal_type
        self.description = description
        self.signal_strength: Optional[SignalStrength] = None
        self.historical_confidence: Optional[HistoricalConfidence] = None
        self.values: Optional[Dict[str, any]] = None
        self.insight_id: Optional[str] = None
    
    @abstractmethod
    def calculate_signal_strength(self) -> SignalStrength:
        """Calculate signal strength for the insight"""
        pass
    
    @abstractmethod
    def calculate_historical_confidence(self) -> HistoricalConfidence:
        """Calculate historical confidence score for the insight"""
        pass
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert insight to dictionary format"""
        return {
            "timestamp": self.timestamp,
            "product": self.product_identifier,
            "price": self.price,
            "indicator_type": self.indicator_type,
            "signal_type": self.signal_type,
            "description": self.description,
            "signal_strength": self.signal_strength.__dict__ if self.signal_strength else None,
            "historical_confidence": self.historical_confidence.__dict__ if self.historical_confidence else None,
            "values": self.values
        }
    
class SMAInsight(TechnicalInsight):
    """SMA crossover and trend insights with historical significance testing"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 price: float,
                 sma_value: float,
                 prev_price: float,
                 prev_sma: float,
                 period: int,
                 is_bullish: bool,
                 signal_type: str):  # Added signal_type parameter
        indicator_type = "trend"
        
        # Generate appropriate description based on signal type
        if signal_type == "sma_crossover":
            description = f"{product_identifier}: Current price of {price} crossed {'above' if is_bullish else 'below'} {period}-day SMA"
        else:  # sma_trend
            description = f"{product_identifier}: {period}-day SMA shows {'bullish' if is_bullish else 'bearish'} trend"
            
        super().__init__(timestamp, product_identifier, price, indicator_type, signal_type, description)
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength(
            price, sma_value, prev_sma, period, signal_type, is_bullish
        )
        self.historical_confidence = self.calculate_historical_confidence(
            df, period, is_bullish, signal_type
        )
        self.values = {
            'price': price,
            "sma_value": sma_value,
            "prev_price": prev_price,
            "prev_sma": prev_sma,
            "period": period
        }

    def calculate_signal_strength(self, price: float, sma_value: float, 
                                prev_sma: float, period: int, 
                                signal_type: str, is_bullish: bool) -> SignalStrength:
        """Calculate current signal strength for both crossover and trend signals"""
        # Price deviation
        price_deviation = (price - sma_value) / sma_value
        
        # Thresholds based on period
        deviation_thresholds = {
            20: {'weak': 0.02, 'strong': 0.05},
            50: {'weak': 0.05, 'strong': 0.10},
            200: {'weak': 0.10, 'strong': 0.20}
        }
        t = deviation_thresholds.get(period, deviation_thresholds[50])
        
        # MA slope
        ma_slope = (sma_value - prev_sma) / prev_sma
        
        if signal_type == "sma_crossover":
            # Normalize deviation and slope for crossover
            normalized_dev = price_deviation / t['weak']
            normalized_slope = ma_slope / 0.005
            
            # Combined strength score for crossover
            strength_score = 1 / (1 + np.exp(-(0.7 * normalized_dev + 0.3 * normalized_slope)))
            
            # Classify strength based on price deviation
            if abs(price_deviation) < t['weak']:
                strength_class = 'weak'
            elif abs(price_deviation) > t['strong']:
                strength_class = 'strong'
            else:
                strength_class = 'moderate'
                
        else:  # sma_trend
            # For trend signals, focus more on MA slope
            normalized_slope = ma_slope / (t['weak'] / 5)  # More sensitive to slope
            trend_alignment = 1 if (is_bullish and ma_slope > 0) or (not is_bullish and ma_slope < 0) else -1
            
            # Combined strength score for trend
            strength_score = 1 / (1 + np.exp(-(0.8 * normalized_slope * trend_alignment + 0.2 * abs(price_deviation))))
            
            # Classify strength based on slope
            if abs(ma_slope) < t['weak'] / 5:
                strength_class = 'weak'
            elif abs(ma_slope) > t['strong'] / 5:
                strength_class = 'strong'
            else:
                strength_class = 'moderate'
            
        return SignalStrength(
            score=min(1.0, strength_score),
            components={
                "price_deviation": price_deviation,
                "ma_slope": ma_slope
            },
            metrics={
                "normalized_deviation": price_deviation / t['weak'],
                "normalized_slope": normalized_slope
            },
            classification=strength_class
        )

    def calculate_historical_confidence(self, df: pd.DataFrame, 
                                     period: int, is_bullish: bool,
                                     signal_type: str) -> HistoricalConfidence:
        """Calculate historical significance based on signal type"""
        from scipy import stats
        
        forward_period = 20
        signals = []
        
        for i in range(len(df) - forward_period):
            price = df.iloc[i]['close']
            sma = df.iloc[i][f'sma_{period}']
            prev_price = df.iloc[i-1]['close']
            prev_sma = df.iloc[i-1][f'sma_{period}']
            
            signal_detected = False
            if signal_type == "sma_crossover":
                # Detect crossover
                signal_detected = (is_bullish and prev_price < prev_sma and price > sma) or \
                                (not is_bullish and prev_price > prev_sma and price < sma)
            else:  # sma_trend
                # Detect trend signal based on SMA slope and price position
                ma_slope = (sma - prev_sma) / prev_sma
                price_above_sma = price > sma
                signal_detected = (is_bullish and ma_slope > 0 and price_above_sma) or \
                                (not is_bullish and ma_slope < 0 and not price_above_sma)
            
            if signal_detected:
                future_price = df.iloc[i + forward_period]['close']
                success = (is_bullish and future_price > price) or \
                         (not is_bullish and future_price < price)
                signals.append(1 if success else 0)
        
        # Calculate metrics
        if len(signals) < 5:
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'sample_adequacy': 0.0,
                    'statistical_significance': 0.0
                },
                metrics={
                    'sample_size': len(signals),
                    'p_value': 1.0,
                    'is_significant': False
                }
            )
        
        success_rate = sum(signals) / len(signals)
        p_value = stats.binom_test(sum(signals), len(signals), p=0.5, alternative='greater')
        sample_score = min(1.0, len(signals) / 10)
        
        historical_confidence_score = (
            0.5 * success_rate +
            0.3 * (1 - p_value) +
            0.2 * sample_score
        )
        
        return HistoricalConfidence(
            score=round(min(1, max(0, historical_confidence_score)), 3),
            components={
                'success_rate': success_rate,
                'statistical_significance': 1 - p_value,
                'sample_adequacy': sample_score
            },
            metrics={
                'sample_size': len(signals),
                'p_value': round(p_value, 3),
                'is_significant': p_value < 0.05
            }
        )

    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime, 
                         periods: Dict[str, int] = {'short_term': 20, 'medium_term': 50, 'long_term': 200}) -> List['SMAInsight']:
        """Generate both crossover and trend insights"""
        insights = []
        
        current_price = df.loc[timestamp, 'close']
        prev_price = df.shift(1).loc[timestamp, 'close']

        for period in [periods['short_term'], periods['medium_term'], periods['long_term']]:
            sma_value = df.loc[timestamp, f'sma_{period}']
            prev_sma = df.shift(1).loc[timestamp, f'sma_{period}']
            
            # Check for crossover signals
            if (prev_price < prev_sma and current_price > sma_value) or \
               (prev_price > prev_sma and current_price < sma_value):
                is_bullish = current_price > sma_value
                insight = cls(
                    timestamp, product_identifier, df, current_price,
                    sma_value, prev_price, prev_sma, period,
                    is_bullish, "sma_crossover"
                )
                insights.append(insight)
            
            # Check for trend signals
            ma_slope = (sma_value - prev_sma) / prev_sma
            price_above_sma = current_price > sma_value
            
            # Define trend signal conditions
            trend_threshold = 0.001  # Minimum slope to consider trend
            if abs(ma_slope) > trend_threshold:
                is_bullish = ma_slope > 0 and price_above_sma
                is_bearish = ma_slope < 0 and not price_above_sma
                
                if is_bullish or is_bearish:
                    insight = cls(
                        timestamp, product_identifier, df, current_price,
                        sma_value, prev_price, prev_sma, period,
                        is_bullish, "sma_trend"
                    )
                    insights.append(insight)
            
        return insights
    
class RSIInsight(TechnicalInsight):
    """RSI overbought/oversold technical insight implementation"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 rsi: float):
        # Determine if overbought or oversold
        is_overbought = rsi > 70
        indicator_type = "momentum"
        signal_type = "rsi_overbought" if is_overbought else "rsi_oversold"
        description = f"{product_identifier}: RSI indicates {'overbought' if is_overbought else 'oversold'} conditions at {rsi:.1f}"
        
        # Initialize base class
        super().__init__(timestamp, product_identifier, df['close'].iloc[-1], indicator_type, signal_type, description)
        
        # Store RSI-specific attributes
        self.rsi = rsi
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength()
        self.historical_confidence = self.calculate_historical_confidence(df, is_overbought)

        self.values = {
            "rsi": rsi
        }

    def calculate_signal_strength(self) -> SignalStrength:
        """
        Calculate RSI signal strength based on deviation from thresholds
        Returns normalized strength score between 0 and 1
        """
        # Calculate base strength based on RSI deviation from threshold
        if self.rsi > 70:
            strength = (self.rsi - 70) / 30  # Normalize deviation from overbought threshold
        else:  # rsi < 30
            strength = (30 - self.rsi) / 30  # Normalize deviation from oversold threshold
        
        # Classify signal strength
        if strength < 0.3:
            strength_class = 'weak'
        elif strength < 0.6:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
            
        return SignalStrength(
            score=min(1.0, strength),
            components={
                "rsi_deviation": strength,
            },
            metrics={
                "raw_rsi": self.rsi,
            },
            classification=strength_class
        )
    
    def calculate_historical_confidence(self, df: pd.DataFrame, is_overbought: bool) -> HistoricalConfidence:
        """
        Calculate historical significance of RSI signal based on:
        1. Historical prediction accuracy
        2. Statistical validation
        3. Sample adequacy
        """
        from scipy import stats
        
        def analyze_historical_signals():
            """Analyze historical RSI signals and their outcomes"""
            signals = []  # 1 for successful prediction, 0 for failure
            forward_period = 10  # Forward-looking period for mean reversion
            
            for i in range(len(df) - forward_period):
                rsi_value = df.iloc[i]['rsi']
                current_price = df.iloc[i]['close']
                
                # Check if signal matches current condition
                if (is_overbought and rsi_value > 70) or \
                   (not is_overbought and rsi_value < 30):
                    
                    # Calculate forward return
                    future_price = df.iloc[i + forward_period]['close']
                    price_change = (future_price - current_price) / current_price
                    
                    # Define success based on expected mean reversion
                    success = (is_overbought and price_change < 0) or \
                             (not is_overbought and price_change > 0)
                    
                    # Add magnitude-weighted success
                    # Weight by how much price moved in expected direction
                    magnitude = abs(price_change)
                    signals.append(1 if success else 0)
                    
                    # Optional: Add return metrics
                    if len(signals) == 1:  # First signal
                        avg_return = abs(price_change)
                        max_return = abs(price_change)
                    else:
                        avg_return = (avg_return * (len(signals)-1) + abs(price_change)) / len(signals)
                        max_return = max(max_return, abs(price_change))
            
            return signals, avg_return if signals else 0, max_return if signals else 0
        
        # Get historical signal outcomes
        signals, avg_return, max_return = analyze_historical_signals()
        
        # Return early if insufficient data
        if len(signals) < 5:  # Minimum sample size
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'statistical_significance': 0.0,
                    'sample_adequacy': 0.0
                },
                metrics={
                    'sample_size': len(signals),
                    'p_value': 1.0,
                    'avg_return': 0.0,
                    'max_return': 0.0,
                    'is_significant': False
                }
            )
        
        # Calculate metrics
        success_rate = sum(signals) / len(signals)
        
        # Statistical significance test
        # H0: Success rate = 0.5 (random chance)
        # H1: Success rate > 0.5 (signal has predictive power)
        p_value = stats.binom_test(sum(signals), len(signals), p=0.5, 
                                 alternative='greater')
        
        # Sample adequacy score
        sample_score = min(1.0, len(signals) / 10)
        
        # Combined historical confidence score
        historical_confidence_score = (
            0.5 * success_rate +           # Historical accuracy
            0.3 * (1 - p_value) +          # Statistical significance
            0.2 * sample_score             # Sample adequacy
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'sample_adequacy': round(sample_score, 3)
            },
            metrics={
                'sample_size': len(signals),
                'p_value': round(p_value, 3),
                'avg_return': round(avg_return, 3),
                'max_return': round(max_return, 3),
                'is_significant': p_value < 0.05
            }
        )

    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime) -> List['RSIInsight']:
        """
        Factory method to generate RSI insights for a given date
        Returns list of RSI insights if conditions are met
        """
        insights = []
        
        # Get current values
        rsi = df.loc[timestamp, 'rsi']
        
        # Generate insight if RSI indicates overbought or oversold
        if rsi > 70 or rsi < 30:
            insight = cls(timestamp, product_identifier, df, rsi)
            insights.append(insight)

        return insights
    

class SupportResistanceInsight(TechnicalInsight):
    """Support and resistance level technical insight implementation"""
    
    # Class-level constants
    LOOKBACK_FULL = 100     # Historical validation window
    LOOKBACK_RECENT = 20    # Recent validation window
    PROXIMITY_THRESHOLD = 0.02  # 2% threshold for price distance
    TOUCH_THRESHOLDS = {
        'historical': 3,    # Number of touches for full historical strength
        'recent': 2        # Number of touches for full recent strength
    }
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 level: float,
                 is_support: bool,
                 current_price: float):
        """
        Initialize Support/Resistance insight
        
        Args:
            timestamp: Timestamp for the insight
            product_identifier: product name or ticker symbol
            df: Price data DataFrame
            level: Support/resistance price level
            is_support: True if support, False if resistance
            current_price: Current price
        """
        indicator_type = "trend"
        level_type = "support" if is_support else "resistance"
        signal_type = f"{level_type}_test"
        description = f"{product_identifier}: Price testing {level_type} at {level:.2f}"
        
        # Initialize base class
        super().__init__(timestamp, product_identifier, current_price, indicator_type, signal_type, description)
        
        # Store specific attributes
        self.level = level
        self.is_support = is_support
        self.distance = abs(current_price - level) / level
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength(df)
        self.historical_confidence = self.calculate_historical_confidence(df)

        self.values = {
            "price": current_price,
            "level": level,
            "level_type": level_type
        }

    def calculate_signal_strength(self, df: pd.DataFrame) -> SignalStrength:
        """
        Calculate signal strength based on:
        1. Price proximity to level
        2. Historical touch points
        3. Recent touch points
        """
        # Calculate price proximity score
        proximity_score = max(0, 1 - (self.distance / self.PROXIMITY_THRESHOLD))
        
        # Calculate touch points
        recent_data = df.tail(self.LOOKBACK_RECENT)
        historical_data = df.tail(self.LOOKBACK_FULL)
        
        historical_touches = sum(
            1 for price in historical_data['close']
            if abs(price - self.level) / self.level < self.PROXIMITY_THRESHOLD
        )
        
        recent_touches = sum(
            1 for price in recent_data['close']
            if abs(price - self.level) / self.level < self.PROXIMITY_THRESHOLD
        )
        
        # Calculate normalized strength scores
        historical_strength = min(1.0, historical_touches / self.TOUCH_THRESHOLDS['historical'])
        recent_strength = min(1.0, recent_touches / self.TOUCH_THRESHOLDS['recent'])
        
        # Combined strength score
        strength_score = (
            0.4 * proximity_score +     # Current relevance
            0.3 * recent_strength +     # Recent validation
            0.3 * historical_strength   # Historical validation
        )
        
        # Determine strength classification
        if strength_score < 0.3:
            strength_class = 'weak'
        elif strength_score < 0.7:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
            
        return SignalStrength(
            score=round(strength_score, 3),
            components={
                "proximity_score": proximity_score,
                "historical_strength": historical_strength,
                "recent_strength": recent_strength
            },
            metrics={
                "historical_touches": historical_touches,
                "recent_touches": recent_touches,
                "distance": self.distance
            },
            classification=strength_class
        )
    
    def calculate_historical_confidence(self, df: pd.DataFrame) -> HistoricalConfidence:
        """
        Calculate historical significance of support/resistance level based on:
        1. Historical reaction accuracy
        2. Statistical validation
        3. Reaction magnitude
        """
        from scipy import stats
        
        def analyze_level_reactions():
            """Analyze historical reactions at this level"""
            reactions = []  # 1 for respect, 0 for break
            returns = []    # Price returns after level test
            
            forward_period = 5  # Forward-looking period for level reaction
            
            for i in range(len(df) - forward_period):
                price = df.iloc[i]['close']
                
                # Check if price tested level
                if abs(price - self.level) / self.level < self.PROXIMITY_THRESHOLD:
                    future_prices = df.iloc[i:i+forward_period]['close']
                    
                    # Calculate price reaction
                    if self.is_support:
                        # Support level should hold price up
                        respected = future_prices.min() >= self.level * 0.98  # Allow 2% wiggle room
                        price_return = (future_prices.max() - price) / price
                    else:
                        # Resistance level should hold price down
                        respected = future_prices.max() <= self.level * 1.02  # Allow 2% wiggle room
                        price_return = (price - future_prices.min()) / price
                    
                    reactions.append(1 if respected else 0)
                    returns.append(price_return)
            
            return reactions, returns
        
        # Get historical reactions
        reactions, returns = analyze_level_reactions()
        
        # Return early if insufficient data
        if len(reactions) < 5:  # Minimum sample requirement
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'statistical_significance': 0.0,
                    'magnitude_score': 0.0
                },
                metrics={
                    'sample_size': len(reactions),
                    'p_value': 1.0,
                    'avg_return': 0.0,
                    'max_return': 0.0,
                    'is_significant': False
                }
            )
        
        # Calculate metrics
        success_rate = sum(reactions) / len(reactions)
        avg_return = sum(returns) / len(returns) if returns else 0
        max_return = max(returns) if returns else 0
        
        # Statistical significance test
        # H0: Success rate = 0.5 (random level)
        # H1: Success rate > 0.5 (significant level)
        p_value = stats.binom_test(sum(reactions), len(reactions), 
                                 p=0.5, alternative='greater')
        
        # Calculate magnitude score based on returns
        magnitude_score = min(1.0, avg_return / 0.02)  # Normalize by expected 2% move
        
        # Combined historical significance score
        historical_confidence_score = (
            0.4 * success_rate +           # Level respect rate
            0.4 * (1 - p_value) +          # Statistical significance
            0.2 * magnitude_score          # Return magnitude
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'magnitude_score': round(magnitude_score, 3)
            },
            metrics={
                'sample_size': len(reactions),
                'p_value': round(p_value, 3),
                'avg_return': round(avg_return, 3),
                'max_return': round(max_return, 3),
                'is_significant': p_value < 0.05
            }
        )

    @classmethod
    def generate_insights(cls, 
                         df: pd.DataFrame, 
                         product_identifier: str, 
                         timestamp: datetime,
                         levels: Dict[str, List[float]]) -> List['SupportResistanceInsight']:
        """
        Factory method to generate support/resistance insights for a given date
        
        Args:
            df: Price data DataFrame
            timestamp: timestamp of the insight
            levels: Dict with 'support' and 'resistance' level lists
            
        Returns:
            List of Support/Resistance insights
        """
        insights = []
        current_price = df.loc[timestamp, 'close']
        prev_price = df.shift(1).loc[timestamp, 'close']
        support_test_price = df.loc[timestamp, 'low'] if not np.isnan(df.loc[timestamp, 'low']) else current_price
        resistance_test_price = df.loc[timestamp, 'high'] if not np.isnan(df.loc[timestamp, 'high']) else current_price
        
        # Check support levels
        for support in levels['support']:
            relative_distance = abs(support_test_price - support) / support
            
            # Check if price is approaching support from above but not broken through
            if relative_distance < cls.PROXIMITY_THRESHOLD and prev_price > current_price:
                insight = cls(        
                    timestamp=timestamp,
                    product_identifier=product_identifier,
                    df=df,
                    level=support,
                    is_support=True,
                    current_price=support_test_price
                )
                insights.append(insight)

        # Check resistance levels
        for resistance in levels['resistance']:
            relative_distance = abs(resistance_test_price - resistance) / resistance
            
            # Check if price is approaching resistance from below but not broken through
            if relative_distance < cls.PROXIMITY_THRESHOLD and prev_price < current_price:
                insight = cls(
                    timestamp=timestamp,
                    product_identifier=product_identifier,
                    df=df,
                    level=resistance,
                    is_support=False,
                    current_price=resistance_test_price
                )
                insights.append(insight)
        
        return insights
    
class MACDInsight(TechnicalInsight):
    """MACD crossover technical insight implementation"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 macd: float,
                 macd_signal: float,
                 prev_macd: float,
                 prev_signal: float):
        
        # Determine crossover direction
        self.is_bullish = prev_macd < prev_signal and macd > macd_signal
        indicator_type = "momentum"
        signal_type = "macd_crossover"
        description = f"{product_identifier}: MACD {'bullish' if self.is_bullish else 'bearish'} crossover"
        
        # Initialize base class
        super().__init__(timestamp, product_identifier, df['close'].iloc[-1], indicator_type, signal_type, description)
        
        # Store MACD-specific attributes
        self.macd = macd
        self.macd_signal = macd_signal
        self.prev_macd = prev_macd
        self.prev_signal = prev_signal
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength()
        self.historical_confidence = self.calculate_historical_confidence(df)
        
        self.values = {
            "macd": macd,
            "macd_signal": macd,
            "prev_macd": prev_macd,
            "prev_signal": prev_signal
        }

    def calculate_signal_strength(self) -> SignalStrength:
        """
        Calculate MACD signal strength based on:
        1. Crossover magnitude relative to signal line
        2. Momentum of crossover
        """
        # Calculate crossover magnitude
        crossover_magnitude = abs(self.macd - self.macd_signal) / abs(self.macd_signal)
        
        # Calculate momentum (change in MACD)
        macd_momentum = abs(self.macd - self.prev_macd) / abs(self.prev_macd)
        
        # Normalize scores
        norm_magnitude = min(1.0, crossover_magnitude * 5)  # Typical crossovers are 0.1-0.2
        norm_momentum = min(1.0, macd_momentum * 10)  # Scale momentum appropriately
        
        # Combined strength score
        strength_score = (
            0.7 * norm_magnitude +  # Crossover magnitude more important
            0.3 * norm_momentum    # Momentum secondary
        )
        
        # Classify strength
        if strength_score < 0.3:
            strength_class = 'weak'
        elif strength_score < 0.7:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
            
        return SignalStrength(
            score=round(strength_score, 3),
            components={
                "crossover_magnitude": round(norm_magnitude, 3),
                "momentum": round(norm_momentum, 3)
            },
            metrics={
                "raw_magnitude": round(crossover_magnitude, 3),
                "raw_momentum": round(macd_momentum, 3)
            },
            classification=strength_class
        )

    def calculate_historical_confidence(self, df: pd.DataFrame) -> HistoricalConfidence:
        """
        Calculate historical significance of MACD signal based on:
        1. Historical prediction accuracy
        2. Statistical validation
        3. Return magnitude after signals
        """
        from scipy import stats
        
        def analyze_historical_signals():
            """Analyze historical MACD crossovers and their outcomes"""
            signals = []
            returns = []
            forward_period = 10  # Forward-looking period
            
            for i in range(len(df) - forward_period):
                macd_current = df.iloc[i]['macd']
                macd_prev = df.iloc[i-1]['macd']
                signal_current = df.iloc[i]['macd_signal']
                signal_prev = df.iloc[i-1]['macd_signal']
                
                # Check for same type of crossover
                is_cross = (self.is_bullish and 
                          macd_prev < signal_prev and 
                          macd_current > signal_current) or \
                         (not self.is_bullish and 
                          macd_prev > signal_prev and 
                          macd_current < signal_current)
                
                if is_cross:
                    current_price = df.iloc[i]['close']
                    future_price = df.iloc[i + forward_period]['close']
                    price_return = (future_price - current_price) / current_price
                    
                    # Define success based on direction
                    success = (self.is_bullish and price_return > 0) or \
                             (not self.is_bullish and price_return < 0)
                    
                    signals.append(1 if success else 0)
                    returns.append(abs(price_return))
            
            return signals, returns
        
        # Get historical signal outcomes
        signals, returns = analyze_historical_signals()
        
        # Return early if insufficient data
        if len(signals) < 5:  # Minimum sample requirement
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'statistical_significance': 0.0,
                    'return_magnitude': 0.0
                },
                metrics={
                    'sample_size': len(signals),
                    'p_value': 1.0,
                    'avg_return': 0.0,
                    'max_return': 0.0,
                    'is_significant': False
                }
            )
        
        # Calculate metrics
        success_rate = sum(signals) / len(signals)
        avg_return = sum(returns) / len(returns)
        max_return = max(returns)
        
        # Statistical significance test
        p_value = stats.binom_test(sum(signals), len(signals), 
                                 p=0.5, alternative='greater')
        
        # Return magnitude score (normalize by expected return)
        return_score = min(1.0, avg_return / 0.02)  # Expecting 2% average move
        
        # Combined historical confidence score
        historical_confidence_score = (
            0.4 * success_rate +           # Historical accuracy
            0.4 * (1 - p_value) +          # Statistical significance
            0.2 * return_score             # Return magnitude
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'return_magnitude': round(return_score, 3)
            },
            metrics={
                'sample_size': len(signals),
                'p_value': round(p_value, 3),
                'avg_return': round(avg_return, 3),
                'max_return': round(max_return, 3),
                'is_significant': p_value < 0.05
            }
        )
    
    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime) -> List[TechnicalInsight]:
        """Generate MACD crossover insights"""
        insights = []
        
        macd = df.loc[timestamp, 'macd']
        macd_signal = df.loc[timestamp, 'macd_signal']
        prev_macd = df.shift(1).loc[timestamp, 'macd']
        prev_signal = df.shift(1).loc[timestamp, 'macd_signal']
        
        # Check for crossover
        if (prev_macd < prev_signal and macd > macd_signal) or \
        (prev_macd > prev_signal and macd < macd_signal):
            
            insight = cls(
                timestamp=timestamp,
                product_identifier=product_identifier,
                df=df,
                macd=macd,
                macd_signal=macd_signal,
                prev_macd=prev_macd,
                prev_signal=prev_signal
            )
            
            insights.append(insight)
        
        return insights
    
class BollingerBandInsight(TechnicalInsight):
    """Bollinger Band technical insight implementation with historical significance"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 current_price: float,
                 bb_high: float,
                 bb_low: float,
                 bb_mid: float):
        
        # Determine break direction
        self.is_upward_break = current_price > bb_high
        indicator_type = "volatility"
        signal_type = "bollinger_breakout"
        description = f"{product_identifier}: Price broke {'above' if self.is_upward_break else 'below'} Bollinger Band"
        
        super().__init__(timestamp, product_identifier, current_price, indicator_type, signal_type, description)
        
        self.bb_high = bb_high
        self.bb_low = bb_low
        self.bb_mid = bb_mid
        
        # Calculate BB width metrics
        self.bb_width = (bb_high - bb_low) / bb_mid
        self.bb_width_percentile = (
            df['bb_high'] - df['bb_low']
        ).div(df['bb_mid']).rank(pct=True).loc[timestamp]
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength()
        self.historical_confidence = self.calculate_historical_confidence(df)

        self.values = {
            "bb_high": bb_high,
            "bb_low": bb_low,
            "bb_mid": bb_mid
        }
        
    def calculate_signal_strength(self) -> SignalStrength:
        """
        Calculate signal strength based on:
        1. Break magnitude (distance beyond band)
        2. BB width context
        """
        # Calculate break magnitude
        if self.is_upward_break:
            break_magnitude = (self.price - self.bb_high) / self.bb_high
        else:
            break_magnitude = (self.bb_low - self.price) / self.bb_low
            
        # Normalize break magnitude by BB width
        normalized_break = break_magnitude / (self.bb_width / 2)

        
        # Combined strength score
        strength_score = (
            0.7 * normalized_break +  # Break magnitude
            0.3 * self.bb_width_percentile  # Band width context
        )
        
        # Classify strength
        if strength_score < 0.3:
            strength_class = 'weak'
        elif strength_score < 0.7:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
            
        return SignalStrength(
            score=round(min(1.0, strength_score), 3),
            components={
                "break_magnitude": round(normalized_break, 3),
                "width_context": round(self.bb_width_percentile, 3)
            },
            metrics={
                "raw_break": round(break_magnitude, 3),
                "bb_width": round(self.bb_width, 3),
            },
            classification=strength_class
        )
        
    def calculate_historical_confidence(self, df: pd.DataFrame) -> HistoricalConfidence:
        """
        Calculate historical significance based on:
        1. Historical success rate of similar breaks
        2. Statistical validation
        3. Return magnitude analysis
        """
        from scipy import stats
        
        def analyze_historical_breaks():
            """Analyze historical BB breaks and their outcomes"""
            signals = []
            returns = []
            forward_period = 10  # Forward-looking period
            
            for i in range(len(df) - forward_period):
                price = df.iloc[i]['close']
                bb_high = df.iloc[i]['bb_high']
                bb_low = df.iloc[i]['bb_low']
                
                # Check for similar break
                if ((self.is_upward_break and price > bb_high) or
                    (not self.is_upward_break and price < bb_low)):
                    
                    future_prices = df.iloc[i:i+forward_period]['close']
                    
                    # Calculate return
                    if self.is_upward_break:
                        # Expect mean reversion for upward breaks
                        max_return = (price - future_prices.min()) / price
                        success = future_prices.min() < df.iloc[i]['bb_mid']
                    else:
                        # Expect mean reversion for downward breaks
                        max_return = (future_prices.max() - price) / price
                        success = future_prices.max() > df.iloc[i]['bb_mid']
                    
                    signals.append(1 if success else 0)
                    returns.append(max_return)
            
            return signals, returns
        
        # Get historical signal outcomes
        signals, returns = analyze_historical_breaks()
        
        # Return early if insufficient data
        if len(signals) < 5:
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'statistical_significance': 0.0,
                    'return_magnitude': 0.0
                },
                metrics={
                    'sample_size': len(signals),
                    'p_value': 1.0,
                    'avg_return': 0.0,
                    'max_return': 0.0,
                    'is_significant': False
                }
            )
        
        # Calculate metrics
        success_rate = sum(signals) / len(signals)
        avg_return = sum(returns) / len(returns)
        max_return = max(returns)
        
        # Statistical significance test
        p_value = stats.binom_test(sum(signals), len(signals), 
                                 p=0.5, alternative='greater')
        
        # Return magnitude score
        return_score = min(1.0, avg_return / 0.02)  # Normalize by expected 2% move
        
        # Combined confidence score
        historical_confidence_score = (
            0.4 * success_rate +           # Historical accuracy
            0.4 * (1 - p_value) +          # Statistical significance
            0.2 * return_score            # Return magnitude
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'return_magnitude': round(return_score, 3)
            },
            metrics={
                'sample_size': len(signals),
                'p_value': round(p_value, 3),
                'avg_return': round(avg_return, 3),
                'max_return': round(max_return, 3),
                'is_significant': p_value < 0.05
            }
        )

    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime) -> List['BollingerBandInsight']:
        """Generate Bollinger Band insights"""
        current_price = df.loc[timestamp, 'close']
        bb_high = df.loc[timestamp, 'bb_high']
        bb_low = df.loc[timestamp, 'bb_low']
        bb_mid = df.loc[timestamp, 'bb_mid']
        
        insights = []
        
        # Check for band breaks
        if current_price > bb_high or current_price < bb_low:
            insight = cls(
                timestamp=timestamp,
                product_identifier=product_identifier,
                df=df,
                current_price=current_price,
                bb_high=bb_high,
                bb_low=bb_low,
                bb_mid=bb_mid,
            )
            insights.append(insight)
        
        return insights


class HighLowInsight(TechnicalInsight):
    """New High/Low technical insight with historical significance testing"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 period: int,
                 is_high: bool,
                 current_price: float,
                 prior_level: float):
        
        indicator_type = "momentum"
        signal_type = "new_high" if is_high else "new_low"
        description = f"{product_identifier}: New {period}-day {'high' if is_high else 'low'}: {current_price:.2f}"
        
        super().__init__(timestamp, product_identifier, current_price, indicator_type, signal_type, description)
        
        self.period = period
        self.is_high = is_high
        self.prior_level = prior_level
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength(df)
        self.historical_confidence = self.calculate_historical_confidence(df)

        self.values = {
            "prior_level": prior_level,
            "period": period
        }

    def calculate_signal_strength(self, df: pd.DataFrame) -> SignalStrength:
        """
        Calculate signal strength based on:
        1. Break magnitude
        2. Price momentum
        """
        # Calculate break strength
        if self.is_high:
            break_strength = (self.price - self.prior_level) / self.prior_level
        else:
            break_strength = (self.prior_level - self.price) / self.prior_level
            
        # Calculate momentum (rate of new highs/lows)
        recent_data = df. tail(5)
        signal_key = f'new_high_{self.period}' if self.is_high else f'new_low_{self.period}'
        momentum_score = len(recent_data[recent_data[signal_key]]) / 5
        
        # Combined strength score
        strength_score = (
            0.7 * min(1.0, break_strength / 0.02) +  # Break magnitude
            0.3 * momentum_score                     # Recent momentum
        )
        
        # Classify strength
        if strength_score < 0.3:
            strength_class = 'weak'
        elif strength_score < 0.7:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
            
        return SignalStrength(
            score=round(strength_score, 3),
            components={
                "break_strength": round(min(1.0, break_strength / 0.02), 3),
                "momentum": round(momentum_score, 3)
            },
            metrics={
                "raw_break": round(break_strength, 3),
                "consecutive_signals": int(momentum_score * 5)
            },
            classification=strength_class
        )

    def calculate_historical_confidence(self, df: pd.DataFrame) -> HistoricalConfidence:
        """
        Calculate historical significance based on:
        1. Forward return analysis
        2. Statistical validation
        3. Trend continuation rate
        """
        from scipy import stats
        
        def analyze_historical_signals():
            """Analyze historical new high/low signals"""
            signals = []
            returns = []
            forward_period = 10  # Forward-looking period
            
            for i in range(len(df) - forward_period):
                signal_key = f'new_high_{self.period}' if self.is_high else f'new_low_{self.period}'
                if df.iloc[i][signal_key]:
                    current_price = df.iloc[i]['close']
                    future_price = df.iloc[i + forward_period]['close']
                    price_change = (future_price - current_price) / current_price
                    
                    # Success criteria: trend continuation
                    success = (self.is_high and price_change > 0) or \
                             (not self.is_high and price_change < 0)
                    
                    signals.append(1 if success else 0)
                    returns.append(abs(price_change))
            
            return signals, returns
        
        # Get historical outcomes
        signals, returns = analyze_historical_signals()
        
        # Return early if insufficient data
        if len(signals) < 5:
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'statistical_significance': 0.0,
                    'return_magnitude': 0.0
                },
                metrics={
                    'sample_size': len(signals),
                    'p_value': 1.0,
                    'avg_return': 0.0,
                    'max_return': 0.0,
                    'is_significant': False
                }
            )
        
        # Calculate metrics
        success_rate = sum(signals) / len(signals)
        avg_return = sum(returns) / len(returns)
        max_return = max(returns)
        
        # Statistical test
        p_value = stats.binom_test(sum(signals), len(signals), 
                                 p=0.5, alternative='greater')
        
        # Return magnitude score
        return_score = min(1.0, avg_return / 0.02)  # Normalize by expected 2% move
        
        # Combined historical confidence score
        historical_confidence_score = (
            0.4 * success_rate +           # Historical success rate
            0.4 * (1 - p_value) +          # Statistical significance
            0.2 * return_score            # Return magnitude
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'return_magnitude': round(return_score, 3)
            },
            metrics={
                'sample_size': len(signals),
                'p_value': round(p_value, 3),
                'avg_return': round(avg_return, 3),
                'max_return': round(max_return, 3),
                'is_significant': p_value < 0.05
            }
        )
    
    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime, high_low_lookback: Dict[str, int] = {'short': 20, 'medium': 50, 'long': 252}) -> List['HighLowInsight']:
        """Generate insights based on new highs/lows with historical significance"""
        insights = []
        
        for period, days in high_low_lookback.items():
            # Check for new highs
            if df.loc[timestamp, f'new_high_{days}']:
                insights.append(cls(
                    timestamp=timestamp,
                    product_identifier=product_identifier,
                    df=df,
                    period=days,
                    is_high=True,
                    current_price=df.loc[timestamp, 'high'],
                    prior_level=df.loc[:timestamp].shift(1)[f'rolling_high_{days}'].iloc[-1]
                ))
                
            # Check for new lows
            if df.loc[timestamp, f'new_low_{days}']:
                insights.append(cls(
                    timestamp=timestamp,
                    product_identifier=product_identifier,
                    df=df,
                    period=days,
                    is_high=False,
                    current_price=df.loc[timestamp, 'low'],
                    prior_level=df.loc[:timestamp].shift(1)[f'rolling_low_{days}'].iloc[-1]
                ))
        
        return insights
    
class ReturnInsight(TechnicalInsight):
    """Unified return insight implementation for both period and YTD returns"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 return_val: float,
                 period: Union[int, str]  # e.g., 20 or 'ytd'
                 ):
        indicator_type = "return"
        super().__init__(timestamp, product_identifier, df['close'].iloc[-1], indicator_type, "" , "")
        
        self.return_val = return_val
        self.period = period
        self.daily_vol = df['return_1d'].std()
        self.vol_regime = df['volatility'].rank(pct=True).loc[timestamp]
        
        # Calculate period-specific metrics
        if period == 'ytd':
            ytd_start = df.loc[timestamp.replace(month=1, day=1):timestamp]
            self.period_vol = ytd_start['return_1d'].std() * np.sqrt(252)
            self.consecutive_periods = sum(
                1 for r in df['return_20d'].tail(6) 
                if (r > 0) == (return_val > 0)
            )
            self.signal_type = "ytd_performance"
            self.description = f"{product_identifier}: Strong YTD performance: {return_val:.1f}%"
        else:
            period_days = period
            self.period_vol = df[f'return_{period}d'].std()
            self.z_score = return_val / (self.daily_vol * np.sqrt(period_days))
            self.consecutive_periods = sum(
                1 for r in df[f'return_{period}d'].tail(3) 
                if (r > 0) == (return_val > 0)
            )
            self.signal_type = "significant_return"
            self.description = f"{product_identifier}: Significant {period} return of {return_val:.1f}%"
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength()
        self.historical_confidence = self.calculate_historical_confidence(df)
        self.values = {
            "return": return_val,
            "period": period

        }
    
    def calculate_signal_strength(self) -> SignalStrength:
        """
        Calculate return signal strength based on:
        1. Return magnitude (absolute or risk-adjusted)
        2. Return consistency
        """
        if self.period == 'ytd':
            # YTD strength calculation
            return_score = min(abs(self.return_val) / 40, 1.0)
            risk_adj_score = min(abs(self.return_val / self.period_vol) / 2, 1.0)
        else:
            # Period return strength calculation
            return_score = min(abs(self.z_score) / 3, 1.0)
            risk_adj_score = min(abs(self.return_val / self.period_vol) / 2, 1.0)
    
        
        # Combined strength score
        strength_score = (
            0.7 * return_score +
            0.3 * risk_adj_score
        )
        
        # Classify strength
        if strength_score < 0.3:
            strength_class = 'weak'
        elif strength_score < 0.7:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
        
        return SignalStrength(
            score=round(strength_score, 3),
            components={
                "return_score": return_score,
                "risk_adjusted_score": risk_adj_score
            },
            metrics={
                "return_value": self.return_val,
                "volatility": self.period_vol,
                "z_score": getattr(self, 'z_score', None)
            },
            classification=strength_class
        )

    def calculate_historical_confidence(self, df: pd.DataFrame) -> HistoricalConfidence:
        """Calculate historical significance of return signal"""
        from scipy import stats
        
        def analyze_historical_returns():
            """Analyze historical returns and their outcomes"""
            similar_moves = []
            forward_returns = []
            
            if self.period == 'ytd':
                # YTD analysis
                current_month = self.timestamp.month
                days_into_year = (self.timestamp - self.timestamp.replace(month=1, day=1)).days
                forward_period = 60  # Look forward ~3 months
                
                for year in range(self.timestamp.year - 5, self.timestamp.year):
                    try:
                        year_start = df.index[df.index.year == year][0]
                        current_point = year_start + pd.Timedelta(days=days_into_year)
                        if current_point not in df.index:
                            continue
                            
                        ytd_return = df.loc[current_point, 'accumulated_return_ytd']
                        if abs(ytd_return) > abs(self.return_val) * 0.7:
                            similar_moves.append(ytd_return)
                            
                            # Forward return calculation
                            future_point = min(
                                current_point + pd.Timedelta(days=forward_period),
                                df.index[df.index.year == year][-1]
                            )
                            forward_return = (df.loc[future_point, 'close'] - 
                                            df.loc[current_point, 'close']) / \
                                            df.loc[current_point, 'close'] * 100
                            forward_returns.append(forward_return)
                            
                    except (KeyError, IndexError):
                        continue
            else:
                # Period return analysis
                period_days = self.period
                forward_period = min(period_days // 2, 10)  # Forward looking period
                
                for i in range(len(df) - forward_period):
                    if i + period_days < len(df):
                        period_return = df[f'return_{period_days}d'].iloc[i]
                        if abs(period_return) > abs(self.return_val) * 0.8:
                            similar_moves.append(period_return)
                            forward_return = df[f'return_{period_days}d'].iloc[i + period_days]
                            forward_returns.append(forward_return)
            
            return similar_moves, forward_returns
        
        similar_moves, forward_returns = analyze_historical_returns()
        
        # Minimum sample size
        min_samples = 3 if self.period == 'ytd' else 5
        if len(similar_moves) < min_samples:
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'persistence_score': 0.0,
                    'sample_adequacy': 0.0
                },
                metrics={
                    'sample_size': len(similar_moves),
                    'avg_forward_return': 0.0,
                    'is_significant': False
                }
            )
        
        # Calculate metrics
        successes = sum(1 for r1, r2 in zip(similar_moves, forward_returns)
                       if (r1 > 0) == (r2 > 0))
        success_rate = successes / len(similar_moves)
        
        # Statistical significance
        p_value = stats.binom_test(successes, len(similar_moves), 
                                 p=0.5, alternative='greater')
        
        # Return persistence
        persistence_score = min(1.0, np.mean([abs(r) for r in forward_returns]) / 
                              (5 if self.period == 'ytd' else 2))
        
        # Sample adequacy
        max_samples = 5 if self.period == 'ytd' else 10
        sample_score = min(1.0, len(similar_moves) / max_samples)
        
        # Combined historical confidence score
        historical_confidence_score = (
            0.4 * success_rate +
            0.3 * (1 - p_value) +
            0.3 * sample_score
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'sample_adequacy': round(sample_score, 3)
            },
            metrics={
                'sample_size': len(similar_moves),
                'avg_forward_return': round(np.mean(forward_returns), 3),
                'p_value': round(p_value, 3),
                'is_significant': p_value < 0.05
            }
        )
    
    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime, 
                        return_periods: List[str] = [1, 5, 20, 60, 252]) -> List['ReturnInsight']:
        """
        Generate return-based insights for multiple periods and YTD.
        
        Args:
            df: DataFrame with price and return data
            timestamp: Current date for analysis
            return_periods: List of days periods (e.g., [1, 5, 20, 60, 252])
            
        Returns:
            List of ReturnInsight objects
        """
        insights = []
        daily_vol = df['return_1d'].std()
        
        # Generate period return insights
        for period_days in return_periods:
            return_val = df.loc[timestamp, f'return_{period_days}d']
            
            # Check if return is significant (> 2 std dev)
            if abs(return_val) > daily_vol * np.sqrt(period_days) * 2:
                insight = cls(
                    timestamp=timestamp,
                    product_identifier=product_identifier,
                    df=df,
                    return_val=return_val,
                    period=period_days
                )
                insights.append(insight)
        
        # Generate YTD return insight
        ytd_return = df.loc[timestamp, 'accumulated_return_ytd']
        if abs(ytd_return) > 20:  # Significant YTD move
            insight = cls(
                timestamp=timestamp,
                product_identifier=product_identifier,
                df=df,
                return_val=ytd_return,
                period='ytd'
            )
            insights.append(insight)

        return insights
    
class RateOfChangeInsight(TechnicalInsight):
    """Rate of Change (momentum) insight implementation"""
    
    def __init__(self,
                 timestamp: datetime,
                 product_identifier: str,
                 df: pd.DataFrame,
                 roc_value: float,
                 period: int):
        indicator_type = "momentum"
        signal_type = "rate_of_change"
        description = f"{product_identifier}: {period}-day Rate of Change: {roc_value:.1f}%"
        
        super().__init__(timestamp, product_identifier, df['close'].iloc[-1], indicator_type, signal_type, description)
        
        self.roc_value = roc_value
        self.period = period
        
        # Calculate scores
        self.signal_strength = self.calculate_signal_strength(df)
        self.historical_confidence = self.calculate_historical_confidence(df)

        self.values = {
            "roc": roc_value,
            "period": period
        }
    
    def calculate_signal_strength(self, df: pd.DataFrame) -> SignalStrength:
        """
        Calculate ROC signal strength based on:
        1. Deviation from historical norm (z-score)
        2. Trend persistence (consecutive periods)
        """
        # Calculate ROC z-score
        roc_std = df[f'roc_{self.period}'].std()
        z_score = self.roc_value / roc_std
        
        # Calculate trend persistence
        recent_rocs = df[f'roc_{self.period}'].tail(3)
        trend_direction = self.roc_value > 0
        persistence = sum(1 for roc in recent_rocs if (roc > 0) == trend_direction) / 3
        
        # Normalize components
        z_score_strength = min(abs(z_score) / 3, 1.0)
        persistence_strength = persistence
        
        # Combined strength score
        strength_score = (
            0.7 * z_score_strength +
            0.3 * persistence_strength
        )
        
        # Classify strength
        if strength_score < 0.3:
            strength_class = 'weak'
        elif strength_score < 0.7:
            strength_class = 'moderate'
        else:
            strength_class = 'strong'
        
        return SignalStrength(
            score=round(strength_score, 3),
            components={
                "z_score_strength": z_score_strength,
                "persistence_strength": persistence_strength
            },
            metrics={
                "roc_value": self.roc_value,
                "z_score": z_score,
                "persistence": persistence
            },
            classification=strength_class
        )
    
    def calculate_historical_confidence(self, df: pd.DataFrame) -> HistoricalConfidence:
        """
        Calculate historical significance of ROC signal based on:
        1. Prediction accuracy
        2. Forward return magnitude
        3. Statistical                                                                                                                         
        """
        from scipy import stats
        
        def analyze_historical_signals():
            """Analyze historical ROC signals and their outcomes"""
            signals = []
            forward_returns = []
            
            # Forward-looking period for momentum continuation
            forward_period = min(self.period // 2, 10)
            
            for i in range(len(df) - forward_period):
                roc = df[f'roc_{self.period}'].iloc[i]
                roc_std = df[f'roc_{self.period}'].iloc[:i+1].std()
                
                # Check if signal is similar
                if abs(roc) > 2 * roc_std and (roc > 0) == (self.roc_value > 0):
                    # Calculate forward return
                    future_price = df['close'].iloc[i + forward_period]
                    current_price = df['close'].iloc[i]
                    forward_return = (future_price - current_price) / current_price * 100
                    
                    # Signal success based on momentum continuation
                    success = (forward_return > 0) == (roc > 0)
                    signals.append(1 if success else 0)
                    forward_returns.append(forward_return)
            
            return signals, forward_returns
        
        signals, forward_returns = analyze_historical_signals()
        
        if len(signals) < 5:  # Minimum sample requirement
            return HistoricalConfidence(
                score=0.0,
                components={
                    'success_rate': 0.0,
                    'return_magnitude': 0.0,
                    'statistical_significance': 0.0
                },
                metrics={
                    'sample_size': len(signals),
                    'avg_forward_return': 0.0,
                    'p_value': 1.0,
                    'is_significant': False
                }
            )
        
        # Calculate success rate
        success_rate = sum(signals) / len(signals)
        
        # Statistical significance test
        p_value = stats.binom_test(sum(signals), len(signals), 
                                 p=0.5, alternative='greater')
        
        # Return magnitude score
        avg_return = np.mean([abs(r) for r in forward_returns])
        return_magnitude = min(1.0, avg_return / (5 * df['return_1d'].std()))
        
        # Combined historical confidence score
        historical_confidence_score = (
            0.4 * success_rate +
            0.3 * (1 - p_value) +
            0.3 * return_magnitude
        )
        
        return HistoricalConfidence(
            score=round(historical_confidence_score, 3),
            components={
                'success_rate': round(success_rate, 3),
                'statistical_significance': round(1 - p_value, 3),
                'return_magnitude': round(return_magnitude, 3)
            },
            metrics={
                'sample_size': len(signals),
                'avg_forward_return': round(np.mean(forward_returns), 3),
                'p_value': round(p_value, 3),
                'is_significant': p_value < 0.05
            }
        )
    
    @classmethod
    def generate_insights(cls, df: pd.DataFrame, product_identifier: str, timestamp: datetime, 
                         roc_periods: List[int] = [5, 10, 20, 60]) -> List['RateOfChangeInsight']:
        """
        Generate ROC-based insights for multiple periods.
        
        Args:
            df: DataFrame with price data and ROC calculations
            timestamp: timestamp of the insights
            roc_periods: List of periods to analyze
            
        Returns:
            List of RateOfChangeInsight objects
        """
        insights = []
        
        daily_vol = df['return_1d'].std()
        
        for period in roc_periods:
            roc = df.loc[timestamp, f'roc_{period}']
            roc_std = df[f'roc_{period}'].std()
            
            # Check if ROC is significant (> 2 std dev)
            if abs(roc) > 2 * roc_std:
                insight = cls(
                    timestamp=timestamp,
                    product_identifier=product_identifier,
                    df=df,
                    roc_value=roc,
                    period=period,
                )
                insights.append(insight)
            
        return insights  