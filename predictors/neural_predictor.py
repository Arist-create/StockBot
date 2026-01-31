import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from typing import Tuple, Dict, Any


class LSTMModel:
    """
    LSTM neural network for time series forecasting.
    
    Attributes:
        n_lags: Number of lagged time steps to use as input
        epochs: Number of training epochs
        batch_size: Training batch size
        model: Keras Sequential model
        scaler: MinMaxScaler for data normalization
        is_fitted: Whether the model has been trained
    """
    def __init__(self, n_lags: int = 30, epochs: int = 50, batch_size: int = 32):
        self.lag_window = n_lags
        self.training_epochs = epochs
        self.training_batch_size = batch_size
        self.neural_network = None
        self.data_scaler = MinMaxScaler()
        self.is_trained = False

    def _create_sequences(self, time_series_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training: X is a window of n_lags, y is the next value.
        
        Args:
            time_series_data: Normalized time series values
            
        Returns:
            Tuple of (X_sequences, y_values)
        """
        X_sequences, y_values = [], []
        for i in range(self.lag_window, len(time_series_data)):
            X_sequences.append(time_series_data[i - self.lag_window : i])
            y_values.append(time_series_data[i])
        return np.array(X_sequences), np.array(y_values)

    def fit(self, price_series: pd.Series) -> None:
        """
        Train the LSTM model on historical price data.
        
        Args:
            price_series: Time series data for training
        """
        # Data normalization
        price_values = price_series.values.reshape(-1, 1)
        normalized_values = self.data_scaler.fit_transform(price_values).flatten()

        # Train/test split (80/20)
        split_index = int(len(normalized_values) * 0.8)
        training_data = normalized_values[:split_index]
        testing_data = normalized_values[split_index:]

        # Create sequences
        X_train, y_train = self._create_sequences(training_data)
        X_test, y_test = self._create_sequences(testing_data)

        # Store for evaluation
        self.X_test_data = X_test
        self.y_test_data = y_test
        self.test_normalized_data = testing_data  # for inverse transformation

        # Reshape for LSTM: [samples, timesteps, features]
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        # Build model architecture
        self.neural_network = Sequential(
            [
                LSTM(50, return_sequences=True, input_shape=(self.lag_window, 1)),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1),
            ]
        )

        self.neural_network.compile(optimizer=Adam(learning_rate=0.001), loss="mse")

        # Train model (without verbose output to avoid cluttering Telegram)
        self.neural_network.fit(
            X_train, y_train, batch_size=self.training_batch_size, epochs=self.training_epochs, verbose=0
        )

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

        # Predict on test data
        X_test_reshaped = self.X_test_data.reshape((self.X_test_data.shape[0], self.lag_window, 1))
        y_pred_scaled = self.neural_network.predict(X_test_reshaped, verbose=0).flatten()
        y_true_scaled = self.y_test_data

        # Inverse scaling
        y_pred = self.data_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true = self.data_scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()

        rmse_score = np.sqrt(mean_squared_error(y_true, y_pred))
        mape_score = mean_absolute_percentage_error(y_true, y_pred) * 100

        return {
            "model_name": "LSTM",
            "rmse": rmse_score,
            "mape": mape_score,
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def forecast(self, last_window: np.ndarray, steps: int = 30) -> np.ndarray:
        """
        Generate recursive forecast for `steps` ahead.
        
        Args:
            last_window: Last n_lags values (must be original scale, not normalized!)
            steps: Number of steps to forecast
            
        Returns:
            Array of forecasted values in original scale
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained!")

        # Normalize the last values
        last_window_normalized = self.data_scaler.transform(last_window.reshape(-1, 1)).flatten()
        current_sequence = last_window_normalized.copy()
        normalized_predictions = []

        for _ in range(steps):
            # Prepare input for prediction
            model_input = current_sequence[-self.lag_window :].reshape((1, self.lag_window, 1))
            predicted_normalized = self.neural_network.predict(model_input, verbose=0)[0, 0]
            normalized_predictions.append(predicted_normalized)

            # Update sequence with new prediction
            current_sequence = np.append(current_sequence, predicted_normalized)

        # Inverse scaling to return to original values
        normalized_predictions = np.array(normalized_predictions).reshape(-1, 1)
        forecast_values = self.data_scaler.inverse_transform(normalized_predictions).flatten()
        return forecast_values
