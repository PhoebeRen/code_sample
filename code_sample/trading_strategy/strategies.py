import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from loguru import logger

class Strategies:
    """
    Class used to implement trading strategies.
    Add more strategies (algorithms) as new methods.
    """

    def __init__(self, stock_data):
        """
        Initialize with a stock DataFrame.
        :param stock_data: DataFrame with columns ['Date', 'Close_TICKER', 'Volume_TICKER', ...]
        """
        self.stock_data = stock_data.copy()
        logger.info("Initialized Strategies class with data containing {} rows.", len(self.stock_data))

    def feature_engineering_rf(self, ticker):
        """
        Feature engineering for random forest classifier.
        Sharable with other strategies.
        Returns DataFrame with features and target, feature column names, and price/volume column names.
        """
        close_col = f'{ticker}_Close'
        vol_col = f'{ticker}_Volume'

        # Check for required columns
        for col in [close_col, vol_col]:
            if col not in self.stock_data.columns:
                logger.warning(f"Missing column for {ticker}: {col}, skipping.")
                return None, None, None, None

        # Prepare DataFrame: filter, sort, set index
        df = self.stock_data[['Date', close_col, vol_col]].copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        max_date = df['Date'].max()
        five_years_ago = (max_date - pd.DateOffset(years=5)).normalize()
        df = df[df['Date'] >= five_years_ago]
        df = df.set_index('Date')
        logger.info(f"[{ticker}] Loaded and filtered to last 5 years ({five_years_ago.date()} to {max_date.date()}), {len(df)} rows.")


        # --- Feature engineering ---
        df['ret'] = df[close_col].pct_change() #Daily return (percent change from previous day’s close).
        df['ma5'] = df[close_col].rolling(5).mean() #5-day simple moving average of the closing price.
        df['ma20'] = df[close_col].rolling(20).mean() #20-day simple moving average of the closing price.
        df['volatility'] = df[close_col].rolling(20).std() # 20-day rolling standard deviation of the closing price (recent price volatility).
        df['momentum_5'] = df[close_col].pct_change(10) #5-day momentum, the percentage price change over the last 5 business days.
        feature_cols = ['ret', 'ma5', 'ma20', 'volatility', 'momentum_5', vol_col]
        df['target'] = (df[close_col] > df[close_col].shift(1)).astype(int) # Target: 1 if price goes up tomorrow vs today, 0 otherwise
        df['target'] = df['target'].shift(-1)
        #for each date, features are based on today's close price and volume, target is the future price movement between today and next bday.
        df = df.dropna(subset=feature_cols)
        #The bottom row is kept and we aim to predict "target" for this row.

        if len(df) < 30:
            logger.warning(f"[{ticker}] Not enough data after feature engineering. Skipping.")
            return None, None, None, None

        return df, feature_cols, close_col, vol_col

    def rf_classifier(self, ticker, test_size=0.2, random_state=42, grid_search=True, n_splits=5):
        """
        RandomForest-based classification strategy
        Returns: dict with backtest DataFrame, accuracy, cv_score, tomorrow prediction, and date.
        """
        df, feature_cols, close_col, vol_col = self.feature_engineering_rf(ticker)
        if df is None:
            logger.warning(f"[{ticker}] Feature engineering returned None, skipping classifier.")
            return None

         # Train/test split: exclude last row for backtest, use last row for prediction
        df_train = df[df['target'].notnull()]
        df_pred = df[df['target'].isnull()]  

        X = df_train[feature_cols]
        y = df_train['target']

        # Backtest split chronologically
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        logger.info(f"[{ticker}] Train size: {len(X_train)}, Test size: {len(X_test)}")

        # Model training and cross-validation
        model = RandomForestClassifier(random_state=random_state)
        mean_cv_score = None

        if grid_search:
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [5, 10, None],
                'min_samples_leaf': [1, 3],
            }
            tscv = TimeSeriesSplit(n_splits=n_splits)
            grid = GridSearchCV(
                model,
                param_grid,
                cv=tscv,
                scoring='accuracy'
            )
            logger.info(f"[{ticker}] Starting GridSearchCV with time series split...")
            grid.fit(X_train, y_train)
            model = grid.best_estimator_
            mean_cv_score = grid.best_score_
            logger.info(f"[{ticker}] Best random forest classifier params: {grid.best_params_}, CV mean accuracy: {mean_cv_score:.2%}")
        else:
            logger.info(f"[{ticker}] Training without grid search...")
            model.fit(X_train, y_train)
            mean_cv_score = model.score(X_test, y_test)

        # Backtest out-of-sample
        y_pred = model.predict(X_test)
        accuracy = np.mean(y_pred == y_test)
        logger.info(f"[{ticker}] Out-of-sample backtest accuracy: {accuracy:.2%}")

        df_test = df_train.iloc[split_idx:].copy()
        df_test['pred_signal'] = y_pred
        df_test['true_signal'] = y_test

        # Tomorrow's prediction (using last row's features)
        if not df_pred.empty:
            X_tomorrow = df_pred[feature_cols]
            pred_tomorrow = model.predict(X_tomorrow)[0]
            pred_label = "UP" if pred_tomorrow == 1 else "DOWN"
            pred_date = df_pred.index[0]
            logger.info(f"[{ticker}] Prediction for next business day (after {pred_date.date()}): {pred_label}")
        else:
            pred_label = None
            pred_date = df.index[-1]

        return {
            'backtest': df_test[['pred_signal', 'true_signal', close_col, vol_col]],
            'accuracy': accuracy,
            'cv_score': mean_cv_score,
            'prediction_tomorrow': pred_label,
            'pred_date': pred_date}

    def trade_multiple(self, tickers, strategy='rf_classifier', **kwargs):
        """
        Run a selected strategy for multiple tickers. 
        Parameters:
         tickers : list
            List of ticker symbols.
         strategy : str
            Name of the strategy function to use (default: 'rf_classifier').
         **kwargs :
            Extra keyword arguments passed to the strategy function (e.g., test_size, random_state, grid_search, n_splits).
        Returns:
         dict with:
            'results': {ticker: result_dict or None}
            'failed':  {ticker: error_message}
        """
        logger.info(f"Running '{strategy}' strategy for {len(tickers)} tickers: {tickers}")
        if kwargs:
            logger.info(f"Passing these extra keyword arguments to strategy '{strategy}': {kwargs}")
        results = {}
        failed = {}
        for ticker in tickers:
            try:
                if strategy == 'rf_classifier':
                    res = self.rf_classifier(ticker, **kwargs)
                # Add more elifs here for additional strategies
                else:
                    msg = f"Strategy '{strategy}' not available."
                    logger.error(msg)
                    failed[ticker] = msg
                    res = None
                if res is not None:
                    results[ticker] = res
                else:
                    msg = f"No result returned for {ticker} with {strategy}."
                    logger.warning(msg)
                    failed[ticker] = msg
            except Exception as e:
                logger.error(f"Error for {ticker}: {e}")
                failed[ticker] = str(e)
                
        logger.info("Completed strategies for all requested tickers.")
        return {'results': results, 'failed': failed}
    
    
## --- Usage Example ---
# if __name__ == "__main__":
#     # Load your historical data from the feather file
#     df = pd.read_feather("sp500_data.feather")

#     # Prompt user for tickers to backtest (comma-separated, case-insensitive)
#     user_input = input("Enter tickers to backtest, separated by commas: ")
#     selected_tickers = [t.strip().upper() for t in user_input.split(",")]

#     # Initialize Strategies class with your loaded data
#     strategies = Strategies(df)

#     # Run the random forest classifier strategy for selected tickers
#     output = strategies.trade_multiple(selected_tickers)

#     # Show successful results
#     print("\n=== Successful Backtests ===")
#     for ticker, res in output['results'].items():
#         print(f"\nTicker: {ticker}")
#         print(f"Backtest accuracy: {res['accuracy']:.2%}")
#         print(f"CV mean accuracy: {res['cv_score']:.2%}")
#         print(f"Prediction for {res['pred_date'].date() + pd.Timedelta(days=1)}: {res['prediction_tomorrow']}")

#     # Show failed tickers and reasons
#     if output['failed']:
#         print("\n=== Failed Tickers ===")
#         for ticker, reason in output['failed'].items():
#             print(f"{ticker}: {reason}")
#     else:
#         print("\nAll tickers ran successfully!")

