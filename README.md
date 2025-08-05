
A Python CLI tool for downloading, refreshing, and running trading strategies on S&P 500 stocks.

---

#Features

- Download & update of S&P 500 stock price data via Yahoo Finance
- Efficiently manage and store data: Only re-downloads stocks with corporate actions (splits/dividends), appends new daily data for all tickers, uses Feather format file for full history, and csv format file for the latest pull
- Add your own algorithms with flexibility: the tool comes with a Random Forest example
- Run using a Command-line interface

---

#Installation

1. Clone the repository:
    git clone https://github.com/PhoebeRen/code_sample.git
    cd code_sample

2. Install Poetry, if not already installed:
    pip install poetry

3. Install all dependencies:
    poetry install

---

#Usage
Run all commands using the Typer CLI in `samplecmd/root.py`.

Example 1: to list all available CLI commands, poetry run python main.py --help

Example 2: to test with a simple CLI command which prints out name, poetry run python main.py self-intro --name "Jiayi Ren"

Example 3: to refresh data and run the sample random forest classifier based trading strategy, poetry run python main.py trade-rfclassifier --tickers "AAPL,MSFT"
           Options:  
                --tickers: Comma-separated ticker symbols (e.g., "AAPL,MSFT")
                --feather-file: Path for historical data (default: code_sample/trading_strategy/sp500_data.feather) 
                --csv-file: Path for latest pull data (default: code_sample/trading_strategy/sp500_latest.csv)
                --test-size: Fraction for backtest split (default: 0.1)
                --grid-search: Use hyperparameter tuning (default: True; to disable grid search, --no-grid-search)
                --n-splits: Number of splits for time series cross-validation (default: 5)


