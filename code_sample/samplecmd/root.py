import typer
from datetime import datetime
from loguru import logger
import pandas as pd
from code_sample.trading_strategy.datapull import DataPull
from code_sample.trading_strategy.strategies import Strategies
app = typer.Typer()


@app.command()
def now():
    """Show the current date and time."""
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

@app.command()
def self_intro(name: str = "Jiayi Ren"): 
    """
    Greet the user by name.
    This function prints a personalized greeting to the user.
    The default name is 'Jiayi Ren' if no name is provided.
   """
    print(f"Hello, my names is {name}")

@app.command()
def trade_rfclassifier(
    tickers: str = typer.Option(..., help="Comma-separated tickers to run strategy on."),
    feather_file: str = typer.Option("code_sample/trading_strategy/sp500_data.feather", help="Feather file for historical data."),
    csv_file: str = typer.Option("code_sample/trading_strategy/sp500_latest.csv", help="CSV file for latest data."),
    test_size: float = typer.Option(0.1, help="Fraction of data for backtest test set."),
    grid_search: bool = typer.Option(True, help="Use grid search for hyperparameter tuning."),
    n_splits: int = typer.Option(5, help="Number of splits for time series cross-validation.")
):
    """
    Refresh S&P500 historical data and implement trading strategy on selected tickers.
    """
    logger.info("Starting data refresh...")
    dp = DataPull(feather_file, csv_file)
    df = dp.update_data()
    if df is None or df.empty:
        logger.error("No data available after refresh. Exiting.")
        raise typer.Exit(1)
    logger.info("Data refresh complete.")

    # Prepare and run strategy
    selected = [t.strip().upper() for t in tickers.split(",")]
    logger.info(f"Running strategies for tickers: {selected}")
    strategy = Strategies(df)
    output = strategy.trade_multiple(
        tickers = selected,
        strategy = 'rf_classifier',
        test_size=test_size,
        grid_search=grid_search,
        n_splits=n_splits
    )

    # Show results
    typer.echo("\n=== Successful Backtests ===")
    for ticker, res in output['results'].items():
        typer.echo(f"\nTicker: {ticker}")
        typer.echo(f"Backtest accuracy: {res['accuracy']:.2%}")
        typer.echo(f"CV mean accuracy: {res['cv_score']:.2%}")
        typer.echo(f"Prediction for {res['pred_date'].date() + pd.Timedelta(days=1)}: {res['prediction_tomorrow']}")

    if output['failed']:
        typer.echo("\n=== Failed Tickers ===")
        for ticker, reason in output['failed'].items():
            typer.echo(f"{ticker}: {reason}")
    else:
        typer.echo("\nAll tickers ran successfully.")


if __name__ == "__main__":
    app()
    





