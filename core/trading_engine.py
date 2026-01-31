import numpy as np
from scipy.signal import argrelextrema
from typing import List, Tuple, Optional
from datetime import timedelta


def detect_trading_signals(price_forecast: np.ndarray, date_list: List[str]) -> dict:
    """
    Identify buy and sell signals in the forecast data.
    Returns a dictionary with dates and prices for each signal type.
    
    Args:
        price_forecast: Array of predicted prices
        date_list: List of corresponding dates
        
    Returns:
        Dictionary containing buy_signals and sell_signals lists
    """
    if len(price_forecast) < 3:
        return {"buy_signals": [], "sell_signals": []}

    # Convert to numpy array
    price_array = np.array(price_forecast)

    # Find local minima and maxima (window = 1)
    buy_indices = argrelextrema(price_array, np.less, order=1)[0]
    sell_indices = argrelextrema(price_array, np.greater, order=1)[0]

    # Format signal lists
    buy_signal_list = [
        {"day": int(i), "date": date_list[i], "price": float(price_array[i])} for i in buy_indices
    ]
    sell_signal_list = [
        {"day": int(i), "date": date_list[i], "price": float(price_array[i])} for i in sell_indices
    ]

    return {"buy_signals": buy_signal_list, "sell_signals": sell_signal_list}


def compute_returns(
    initial_investment: float, price_forecast: np.ndarray, date_list: List[str], current_price: float
) -> dict:
    """
    Calculate profit/loss using a simple trading strategy:
    - Buy at first local minimum
    - Sell at first local maximum after purchase
    - Repeat while signals are available
    
    Args:
        initial_investment: Starting investment amount
        price_forecast: Array of predicted prices
        date_list: List of corresponding dates
        current_price: Current stock price
        
    Returns:
        Dictionary with trading results and recommendations
    """
    trading_signals = detect_trading_signals(price_forecast, date_list)
    buy_opportunities = sorted(trading_signals["buy_signals"], key=lambda x: x["day"])
    sell_opportunities = sorted(trading_signals["sell_signals"], key=lambda x: x["day"])

    trade_history = []
    available_cash = initial_investment
    owned_shares = 0.0
    buy_index = 0
    sell_index = 0

    # Simple strategy: alternate buy and sell
    while buy_index < len(buy_opportunities) and sell_index < len(sell_opportunities):
        buy_signal = buy_opportunities[buy_index]
        # Find first sell signal AFTER the buy signal
        sell_signal = None
        for j in range(sell_index, len(sell_opportunities)):
            if sell_opportunities[j]["day"] > buy_signal["day"]:
                sell_signal = sell_opportunities[j]
                sell_index = j + 1
                break
        if not sell_signal:
            break

        # Execute buy
        shares_purchased = available_cash / buy_signal["price"]
        owned_shares += shares_purchased
        available_cash = 0.0
        trade_history.append(
            {
                "action": "ПОКУПКА",
                "date": buy_signal["date"],
                "price": buy_signal["price"],
                "shares": shares_purchased,
            }
        )

        # Execute sell
        available_cash = owned_shares * sell_signal["price"]
        owned_shares = 0.0
        trade_history.append(
            {
                "action": "ПРОДАЖА",
                "date": sell_signal["date"],
                "price": sell_signal["price"],
                "shares": shares_purchased,
            }
        )

        buy_index += 1

    # If shares remain - ignore them (strategy requires closed positions)
    final_portfolio_value = available_cash  # cash only
    total_profit = final_portfolio_value - initial_investment
    profit_percentage = (total_profit / initial_investment) * 100 if initial_investment > 0 else 0

    # Generate recommendation
    if not trade_history:
        recommendation_text = "No clear trading signals in the next 30 days."
        total_profit = 0.0
        profit_percentage = 0.0
    else:
        recommendation_text = "Follow the signals below to maximize profit."

    return {
        "recommendation": recommendation_text,
        "transactions": trade_history,
        "final_value": round(final_portfolio_value, 2),
        "profit": round(total_profit, 2),
        "profit_pct": round(profit_percentage, 2),
        "signals": trading_signals,
    }


def generate_forecast_dates(base_date, days: int = 30):
    """
    Generate a list of dates for the forecast period.
    
    Args:
        base_date: Starting date (last historical date)
        days: Number of forecast days
        
    Returns:
        List of date strings in YYYY-MM-DD format
    """
    return [
        (base_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, days + 1)
    ]
