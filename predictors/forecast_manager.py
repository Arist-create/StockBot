import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from predictors.randomforest_predictor import RandomForestLagModel
from predictors.prophet_predictor import ProphetModel
from predictors.neural_predictor import LSTMModel


class ForecastEngine:
    """
    Engine for training multiple forecasting models and selecting the best one.
    
    Attributes:
        forecast_days: Number of days to forecast
        models: Dictionary of available prediction models
        results: Dictionary to store model evaluation results
    """
    def __init__(self, forecast_days: int = 30):
        self.forecast_horizon = forecast_days
        self.prediction_models = {
            "RandomForest": RandomForestLagModel(n_lags=10),
            "Prophet": ProphetModel(forecast_horizon_days=30),
            "LSTM": LSTMModel(n_lags=30, epochs=30),
        }
        self.evaluation_results = {}
        self.selected_model_name = None
        self.selected_model = None
        self.selected_metrics = None

    def select_best(
        self, price_series: pd.Series
    ) -> Tuple[Any, str, Dict[str, float], np.ndarray]:
        """
        Train all models and select the best one based on MAPE.
        
        Args:
            price_series: Historical price data
            
        Returns:
            Tuple of (best_model, model_name, metrics, forecast_array)
            
        Raises:
            RuntimeError: If no model can be trained successfully
        """
        lowest_mape = float("inf")
        optimal_forecast = None

        for model_name, model_instance in self.prediction_models.items():
            try:
                print(f"Training model: {model_name}")
                model_instance.fit(price_series)
                performance_metrics = model_instance.evaluate()
                self.evaluation_results[model_name] = performance_metrics

                print(f"   → MAPE: {performance_metrics['mape']:.2f}%, RMSE: {performance_metrics['rmse']:.2f}")

                if performance_metrics["mape"] < lowest_mape:
                    lowest_mape = performance_metrics["mape"]
                    self.selected_model_name = model_name
                    self.selected_model = model_instance
                    self.selected_metrics = performance_metrics

            except Exception as e:
                print(f"Error training {model_name}: {str(e)}")
                continue

        if self.selected_model is None:
            raise RuntimeError("No model could be trained successfully!")

        # Generate forecast for the specified period
        if self.selected_model_name == "RandomForest":
            recent_values = price_series.values[-10:]  # n_lags=10
            optimal_forecast = self.selected_model.forecast(
                recent_values, steps=self.forecast_horizon
            )
        elif self.selected_model_name == "Prophet":
            optimal_forecast = self.selected_model.forecast(steps=self.forecast_horizon)
        elif self.selected_model_name == "LSTM":
            recent_values = price_series.values[-30:]  # n_lags=30
            optimal_forecast = self.selected_model.forecast(
                recent_values, steps=self.forecast_horizon
            )

        return self.selected_model, self.selected_model_name, self.selected_metrics, optimal_forecast
