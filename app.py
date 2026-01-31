import os
import logging
from datetime import datetime
import pandas as pd

from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, BufferedInputFile
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from dotenv import load_dotenv

from core.market_data import get_market_data
from core.chart_generator import generate_chart
from core.trading_engine import compute_returns, generate_forecast_dates
from predictors.forecast_manager import ForecastEngine
from core.audit_logger import log_request

# Configuration
load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN not found in .env")

logging.basicConfig(level=logging.INFO)
telegram_bot = Bot(token=TOKEN)
memory_storage = MemoryStorage()
dispatcher = Dispatcher(storage=memory_storage)
message_router = Router()


# State machine
class UserInputFlow(StatesGroup):
    awaiting_ticker = State()
    awaiting_investment = State()


DISCLAIMER_TEXT = (
    "\n\n⚠️ <b>Important:</b> This bot is for educational purposes only. "
    "Forecasts are based on historical data and are not financial advice. "
    "Do not use results for real investments."
)


@message_router.message(Command("start"))
async def start_command(message: Message, state: FSMContext):
    await message.answer(
        "📈 Hello! I'm a stock forecasting bot.\n\n"
        "Enter company ticker (e.g., AAPL, TSLA):" + DISCLAIMER_TEXT,
        parse_mode="HTML",
    )
    await state.set_state(UserInputFlow.awaiting_ticker)


@message_router.message(UserInputFlow.awaiting_ticker)
async def process_ticker(message: Message, state: FSMContext):
    ticker_symbol = message.text.strip().upper()
    if not ticker_symbol.replace(".", "").replace("-", "").isalpha() or len(ticker_symbol) > 10:
        await message.answer(
            "❌ Invalid ticker. Use letters/numbers (e.g.: BRK.B, AAPL):"
        )
        return
    await state.update_data(ticker=ticker_symbol)
    await message.answer(
        f"Ticker: {ticker_symbol}\nEnter investment amount (in USD, e.g.: 1000):"
    )
    await state.set_state(UserInputFlow.awaiting_investment)


@message_router.message(UserInputFlow.awaiting_investment)
async def process_investment(message: Message, state: FSMContext):
    try:
        investment_amount = float(message.text.strip())
        if investment_amount <= 0 or investment_amount > 1e9:
            raise ValueError
    except ValueError:
        await message.answer("❌ Enter a positive number (up to 1 billion):")
        return

    user_data = await state.get_data()
    ticker_symbol = user_data["ticker"]

    await message.answer(
        f"✅ Received:\nTicker: {ticker_symbol}\nAmount: ${investment_amount:,.2f}\n\n⏳ Analyzing data..."
    )

    try:
        # Load market data
        market_data = get_market_data(ticker_symbol, period_days=730)
        current_price = market_data["Close"].iloc[-1]
        last_date = market_data.index[-1]

        # Model selection and forecast
        forecast_engine = ForecastEngine(forecast_days=30)
        best_model, model_name, metrics, forecast_values = forecast_engine.select_best(market_data["Close"])

        # Generate forecast dates
        forecast_dates = generate_forecast_dates(last_date, 30)

        # Calculate trading strategy
        strategy_results = compute_returns(
            initial_investment=investment_amount,
            price_forecast=forecast_values,
            date_list=forecast_dates,
            current_price=current_price,
        )

        # Generate chart
        chart_buffer = generate_chart(
            market_data["Close"], forecast_values, ticker_symbol, days_history=90, forecast_days=30
        )
        photo_file = BufferedInputFile(
            chart_buffer.getvalue(), filename=f"{ticker_symbol}_forecast.png"
        )
        await message.answer_photo(
            photo=photo_file, caption="📊 History + 30-day forecast"
        )

        # Price change calculation
        price_change_pct = ((forecast_values[-1] - current_price) / current_price) * 100
        change_emoji = "📈" if price_change_pct >= 0 else "📉"
        await message.answer(
            f"{change_emoji} Expected change in 30 days:\n"
            f"${current_price:.2f} → ${forecast_values[-1]:.2f} ({price_change_pct:+.2f}%)"
        )

        # Recommendations
        rec_text = f"💡 {strategy_results['recommendation']}\n\n"
        if strategy_results["transactions"]:
            rec_text += "📋 Trading strategy:\n"
            for transaction in strategy_results["transactions"]:
                action = "🟢 BUY" if transaction["action"] == "ПОКУПКА" else "🔴 SELL"
                rec_text += f"{action} {transaction['date']} at ${transaction['price']:.2f}\n"
            rec_text += f"\n💰 Profit from ${investment_amount:,.2f}: ${strategy_results['profit']:.2f} ({strategy_results['profit_pct']:+.2f}%)"
        else:
            rec_text += f"\n💰 Profit: $0.00 (0.00%)"

        await message.answer(rec_text)
        await message.answer(
            "🔄 Want to try another stock?\n"
            "→ Just enter a new ticker (e.g., MSFT)\n"
            "→ Or press /start to restart" + DISCLAIMER_TEXT,
            parse_mode="HTML",
        )
        # Audit logging
        log_request(
            user_id=message.from_user.id,
            timestamp=datetime.now(),
            ticker_symbol=ticker_symbol,
            investment_amount=investment_amount,
            selected_model=model_name,
            metric_name="MAPE",
            metric_value=metrics["mape"],
            profit_amount=strategy_results["profit"],
        )

    except Exception as e:
        error_msg = f"Error processing request:\n{str(e)[:300]}"
        await message.answer(error_msg)
        logging.error(f"Error for {ticker_symbol}: {e}")

    await state.clear()


@message_router.message()
async def handle_unexpected_input(message: Message, state: FSMContext):
    current_state = await state.get_state()
    if current_state is None:
        # User is outside the flow - might want to start over
        await message.answer(
            "❓ Not sure what you want to do.\n"
            "Please enter a ticker (e.g., GOOGL) or press /start."
            + DISCLAIMER_TEXT,
            parse_mode="HTML",
        )
    else:
        # User is in the middle of the flow - keep current logic
        # (handling already exists in awaiting_ticker/awaiting_investment)
        pass


async def main():
    dispatcher.include_router(message_router)
    await dispatcher.start_polling(telegram_bot)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
