import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from typing import Tuple


class RandomForestLagModel:
    """
    Random Forest model with lag features for time series forecasting.
    
    Attributes:
        n_lags: Number of lag features to create
        model: Random Forest regressor instance
        is_fitted: Whether the model has been trained
    """
    def __init__(self, n_lags: int = 10):
        self.lag_count = n_lags
        self.predictor = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False

    def _create_lag_features(self, price_series: pd.Series) -> pd.DataFrame:
        """
        Create a DataFrame with lagged features.
        
        Args:
            price_series: Time series data
            
        Returns:
            DataFrame with target and lag columns
        """
        feature_dataframe = pd.DataFrame({"target": price_series})
        for lag in range(1, self.lag_count + 1):
            feature_dataframe[f"lag_{lag}"] = feature_dataframe["target"].shift(lag)
        feature_dataframe.dropna(inplace=True)
        return feature_dataframe

    def fit(self, price_series: pd.Series) -> None:
        """
        Train the Random Forest model on historical data.
        
        Args:
            price_series: Time series data for training
        """
        training_data = self._create_lag_features(price_series)
        feature_columns = [f"lag_{i}" for i in range(1, self.lag_count + 1)]
        X_features = training_data[feature_columns]
        y_target = training_data["target"]

        # Train/test split (80/20)
        split_index = int(len(X_features) * 0.8)
        X_train, X_test = X_features[:split_index], X_features[split_index:]
        y_train, y_test = y_target[:split_index], y_target[split_index:]

        self.X_test_data = X_test
        self.y_test_data = y_test

        self.predictor.fit(X_train, y_train)
        self.is_trained = True

    def evaluate(self) -> dict:
        """
        Evaluate model performance on test data.
        
        Returns:
            Dictionary with RMSE and MAPE metrics
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained!")

        predicted_values = self.predictor.predict(self.X_test_data)
        actual_values = self.y_test_data

        rmse_score = np.sqrt(mean_squared_error(actual_values, predicted_values))
        mape_score = mean_absolute_percentage_error(actual_values, predicted_values) * 100  # percentage

        return {
            "model_name": "RandomForestLag",
            "rmse": rmse_score,
            "mape": mape_score,
            "y_pred": predicted_values,
            "y_true": actual_values,
        }

    def forecast(self, last_values: np.ndarray, steps: int = 30) -> np.ndarray:
        """
        Generate forecast for future values.
        
        Args:
            last_values: Array of the last n_lags values
            steps: Number of steps to forecast
            
        Returns:
            Array of forecasted values
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained!")

        if len(last_values) != self.lag_count:
            raise ValueError(f"Expected {self.lag_count} values, got {len(last_values)}")

        forecast_results = []
        current_lags = last_values.copy()

        for _ in range(steps):
            # Predict next value
            next_value = self.predictor.predict(current_lags.reshape(1, -1))[0]
            forecast_results.append(next_value)
            
            # Update lags
            current_lags = np.roll(current_lags, -1)
            current_lags[-1] = next_value

        return np.array(forecast_results)
