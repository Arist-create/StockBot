import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_squared_error
from typing import Dict, Any


class ProphetModel:
    """
    Prophet model for time series forecasting.
    
    Attributes:
        forecast_horizon: Number of days to forecast
        model: Prophet instance
        is_fitted: Whether the model has been trained
    """
    def __init__(self, forecast_horizon_days: int = 30):
        self.forecast_period = forecast_horizon_days
        self.prophet_model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            interval_width=0.95,
        )
        self.is_trained = False
        self.training_data = None
        self.test_data = None

    def _prepare_prophet_dataframe(self, price_series: pd.Series) -> pd.DataFrame:
        """
        Convert Series to Prophet format: ds (date), y (value) columns.
        
        Args:
            price_series: Time series data
            
        Returns:
            DataFrame with Prophet-compatible format
        """
        prophet_dataframe = price_series.reset_index()
        prophet_dataframe.columns = ["ds", "y"]
        prophet_dataframe["ds"] = pd.to_datetime(prophet_dataframe["ds"])
        return prophet_dataframe

    def fit(self, price_series: pd.Series) -> None:
        """
        Train the Prophet model on historical data.
        
        Args:
            price_series: Time series data for training
            
        Raises:
            ValueError: If insufficient data for train/test split
        """
        prophet_dataframe = self._prepare_prophet_dataframe(price_series)

        # Train/test split (keep last `forecast_horizon_days` for testing)
        split_index = len(prophet_dataframe) - self.forecast_period
        if split_index <= 0:
            raise ValueError("Insufficient data for train/test split")

        self.training_data = prophet_dataframe.iloc[:split_index].copy()
        self.test_data = prophet_dataframe.iloc[split_index:].copy()

        # Prophet requires reset index
        self.prophet_model.fit(self.training_data.reset_index(drop=True))
        self.is_trained = True

    def evaluate(self) -> Dict[str, Any]:
        """
        Evaluate model performance on test data.
        
        Returns:
            Dictionary with RMSE and MAPE metrics
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained!")

        # Forecast on test period
        test_future = self.test_data[["ds"]].copy()
        test_forecast = self.prophet_model.predict(test_future)

        y_true = self.test_data["y"].values
        y_pred = test_forecast["yhat"].values

        rmse_score = np.sqrt(mean_squared_error(y_true, y_pred))
        mape_score = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

        return {
            "model_name": "Prophet",
            "rmse": rmse_score,
            "mape": mape_score,
            "y_pred": y_pred,
            "y_true": y_true,
            "forecast_test": test_forecast,  # may be useful for debugging
        }

    def forecast(self, steps: int = 30) -> np.ndarray:
        """
        Generate forecast for `steps` days ahead from the last date in training data.
        
        Args:
            steps: Number of days to forecast
            
        Returns:
            Array of forecasted values
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained!")

        # Create future dates
        last_training_date = self.training_data["ds"].max()
        future_dates = pd.date_range(
            start=last_training_date + pd.Timedelta(days=1), periods=steps, freq="D"
        )
        future_dataframe = pd.DataFrame({"ds": future_dates})

        forecast_result = self.prophet_model.predict(future_dataframe)
        return forecast_result["yhat"].values  # point forecast only
