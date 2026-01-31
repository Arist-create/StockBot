import csv
import os
from datetime import datetime

AUDIT_LOG_FILE = "audit_logs.csv"


def log_request(
    user_id: int,
    timestamp: datetime,
    ticker_symbol: str,
    investment_amount: float,
    selected_model: str,
    metric_name: str,
    metric_value: float,
    profit_amount: float,
):
    """
    Record user request to CSV audit log file.
    
    Args:
        user_id: Telegram user ID
        timestamp: Request timestamp
        ticker_symbol: Stock ticker symbol
        investment_amount: Investment amount in USD
        selected_model: Name of the best performing model
        metric_name: Evaluation metric name (e.g., 'MAPE')
        metric_value: Metric value achieved
        profit_amount: Calculated profit/loss
    """
    file_exists = os.path.isfile(AUDIT_LOG_FILE)

    with open(AUDIT_LOG_FILE, mode="a", newline="", encoding="utf-8") as log_file:
        csv_writer = csv.writer(log_file)
        if not file_exists:
            csv_writer.writerow(
                [
                    "user_id",
                    "timestamp",
                    "ticker_symbol",
                    "investment_amount",
                    "selected_model",
                    "metric_name",
                    "metric_value",
                    "profit_amount",
                ]
            )
        csv_writer.writerow(
            [
                user_id,
                timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                ticker_symbol,
                round(investment_amount, 2),
                selected_model,
                metric_name,
                round(metric_value, 4),
                round(profit_amount, 2),
            ]
        )
