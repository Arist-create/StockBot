import matplotlib

matplotlib.use("Agg")  # Critical for server-side operation without GUI
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from io import BytesIO


def generate_chart(
    historical_prices: pd.Series,
    forecast_values: np.ndarray,
    symbol: str,
    days_history: int = 90,
    forecast_days: int = 30,
) -> BytesIO:
    """
    Generate a chart showing the last `days_history` days of historical data
    plus `forecast_days` of forecast values.
    
    Returns BytesIO containing the PNG image.
    """
    # Take last N days of historical data
    recent_history = historical_prices.tail(days_history)
    historical_dates = recent_history.index
    historical_values = recent_history.values

    # Forecast dates: starting from the day after the last historical date
    last_historical_date = recent_history.index[-1]
    prediction_dates = [
        last_historical_date + timedelta(days=i) for i in range(1, forecast_days + 1)
    ]

    # Create the plot
    plt.figure(figsize=(12, 6))
    plt.plot(historical_dates, historical_values, label="Historical", color="blue", linewidth=2)
    plt.plot(
        prediction_dates,
        forecast_values,
        label="Forecast",
        color="red",
        linestyle="--",
        linewidth=2,
    )

    plt.title(f"{symbol} Stock Price Forecast - {forecast_days} Days", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Price, USD")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Save to buffer
    image_buffer = BytesIO()
    plt.savefig(image_buffer, format="png", dpi=150)
    plt.close()  # Free memory
    image_buffer.seek(0)
    return image_buffer
