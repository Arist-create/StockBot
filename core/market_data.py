import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


def get_market_data(symbol: str, period_days: int = 730) -> pd.DataFrame:
    """
    Fetch historical market data for a given stock symbol.
    Returns DataFrame with a single 'Close' column.
    
    Args:
        symbol: Stock ticker symbol (e.g., 'AAPL')
        period_days: Number of days of historical data to fetch
        
    Returns:
        DataFrame with datetime index and 'Close' price column
        
    Raises:
        ValueError: If data cannot be fetched or is empty
    """
    try:
        # Download historical data
        historical_data = yf.download(
            symbol, period=f"{period_days}d", auto_adjust=True, progress=False
        )

        if historical_data.empty:
            raise ValueError(f"No data returned for {symbol}")

        # Handle multi-index columns (if symbol is single but columns are multi-level)
        if isinstance(historical_data.columns, pd.MultiIndex):
            close_prices = historical_data["Close"].iloc[:, 0]  # take first (only) symbol
        else:
            close_prices = historical_data["Close"]

        # Create clean DataFrame
        price_dataframe = close_prices.to_frame(name="Close")
        price_dataframe.index.name = "Date"
        return price_dataframe

    except Exception as e:
        raise ValueError(f"Failed to load market data for {symbol}: {str(e)}")
