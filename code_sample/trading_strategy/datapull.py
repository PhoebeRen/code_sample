import os
from loguru import logger
import pandas as pd
import yfinance as yf


logger.add("code_sample/trading_strategy/datapull.log", rotation="1 week", retention="4 weeks")

class DataPull:
    """
    DataPull class for S&P 500 stock data management with efficient corporate action handling

    This class handles:
      - Fetching the current list of S&P 500 tickers.
      - Loading existing stock price and volume data.
      - Checks for splits/dividends for each ticker since last update.
      - Refreshes history only for tickers with a corporate action.
      - Pulling latest Close/Volume data from Yahoo Finance for all S&P 500 tickers,
        either from 2020-01-01 (if no data file exists), or just for dates after the last saved date.
      - Appending new data to the existing dataset, avoiding duplicates.
      - Saving the updated dataset with all historical data in a Feather file
      - Saving only the latest pulled data to CSV for easy examination

    Usage:
        data_collection = DataPull('sp500_data.feather', 'sp500_latest.csv')
        df_sp500 = data_collection.update_data()
    """

    def __init__(self, feather_file='sp500_data.feather', csv_file='sp500_latest.csv'):
        self.feather_file = feather_file
        self.csv_file = csv_file
        self.tickers = self._get_sp500_tickers()
        logger.info(f"Initialized DataPull for {len(self.tickers)} tickers.")

    def _get_sp500_tickers(self):
        """
        Fetch the current list of S&P 500 tickers from Wikipedia.
        """
        logger.info("Fetching S&P 500 ticker list...")
        sp500 = pd.read_html('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies')[0]
        tickers = sp500['Symbol'].tolist() 
        clean_tickers = [ticker.replace('.', '-') for ticker in tickers]  
        #Converts tickers like 'BRK.B' to Yahoo-compatible 'BRK-B'.
        return clean_tickers

    def load_historical_data(self):
        """
        Load existing dataset from Feather file, if available.
        Returns None if file doesn't exist.
        """
        if os.path.exists(self.feather_file):
            logger.info(f"Loading existing data from {self.feather_file}...")
            data = pd.read_feather(self.feather_file)
            if 'Date' in data.columns:
                latest_date = pd.to_datetime(data['Date']).max()
                logger.info(f"Latest date in historical data: {latest_date.date()}")
            else:
                logger.warning("No 'Date' column found in historical data.")
            return data
        else:
            logger.info("No existing data file found.")
            return None

    def pull_data(self, tickers, start=None, end=None):
        """
        Download Close and Volume data for given tickers between start and end dates.
        Data is batched to avoid Yahoo's request limits.
        All prices are adjusted if there is corporate action such as split.
        """
        logger.info(f"Downloading data from {start or '2020-01-01'} to {end or 'latest'}...")
        all_data = []
        batch_size = 50
        for i in range(0, len(self.tickers), batch_size):
            batch = tickers[i:i + batch_size]
            logger.info(f"  Downloading batch {i//batch_size + 1}: {batch[0]} to {batch[-1]}")
            data = yf.download(
                batch,
                start=start,
                end=end,
                progress=False,
                group_by='ticker',
                auto_adjust=True
            )

            if data is None or data.empty:
                logger.warning(f"No data for batch {batch[0]} to {batch[-1]}, skipping.")
                continue
            if isinstance(data.columns, pd.MultiIndex):
                col_keep = [col for col in data.columns if col[1] in ('Close', 'Volume')]
                if not col_keep: 
                    logger.warning(f"No Close/Volume columns for batch {batch[0]} to {batch[-1]}, skipping.")
                    continue
                data = data[col_keep]
                data.columns = [f"{col}_{ticker}" for col, ticker in data.columns]
                
            else:
                col_keep = [col for col in ['Close', 'Volume'] if col in data.columns]
                if not col_keep:
                    logger.warning(f"No Close/Volume columns for batch {batch[0]} to {batch[-1]}, skipping.")
                    continue
                data = data[col_keep]
                data.columns = [f"{col}_{batch[0]}" for col in data.columns]
            all_data.append(data)
        if all_data:
            df = pd.concat(all_data, axis=1)
            df.reset_index(inplace=True)
            logger.info(f"Downloaded {df.shape[0]} rows and {df.shape[1]} columns of data.")
            return df
        else:
            logger.warning("No data downloaded for requested tickers and dates.")
            return pd.DataFrame()

        
    def check_corporate_action(self, last_date):
        """
        Checks every ticker for a split or dividend since last data download.
        yfinance automatically adjusts the historical prices if there is a split or dividend
        Returns a list of tickers needing a full refresh.
        """
        logger.info(f"Checking for splits/dividends since {last_date.date()}...")
        tickers_to_refresh = []
        for ticker in self.tickers:
            try:
                yf_ticker = yf.Ticker(ticker)
                actions = yf_ticker.actions
                if not actions.empty:
                    if actions.index.tz is not None:
                        # Convert last_date to same timezone as actions index
                        last_date = pd.Timestamp(last_date).tz_convert(actions.index.tz)
                    else:
                        last_date = pd.Timestamp(last_date)
                    actions = actions.loc[actions.index > last_date]
                    if (actions['Dividends'] > 0).any() or (actions['Stock Splits'] > 0).any():
                        logger.warning(f"Corporate action found for {ticker} since {last_date.date()}.")
                        tickers_to_refresh.append(ticker)
            except Exception as e:
                logger.error(f"Error checking actions for {ticker}: {e}")
        logger.info(f"{len(tickers_to_refresh)} tickers with corporate actions found.")
        return tickers_to_refresh

    def refresh_impacted_tickers(self, hist, tickers):
        """
        Re-downloads and merges full history for tickers with new corporate actions.
        Removes old columns and inserts new ones for only those tickers.
        """
        if not tickers:
            logger.info("No tickers to refresh based on corporate actions.")
            return hist
        logger.info(f"Refreshing {len(tickers)} tickers with new corporate actions...")
        refreshed_df = self.pull_data(tickers, start='2020-01-01')
        if refreshed_df.empty:
            logger.warning("No new data downloaded for tickers with corporate actions.")
            return hist
        # Remove old columns for refreshed tickers to avoid duplication
        for ticker in tickers:
            for col_type in ['Close', 'Volume']:
                colname = f"{col_type}_{ticker}"
                if colname in hist.columns:
                    hist = hist.drop(columns=[colname])
        # Merge new columns in, joining on 'Date'
        hist = pd.merge(hist, refreshed_df, on='Date', how='outer', sort=True)
        hist = hist.sort_values('Date').drop_duplicates(subset=['Date'])
        logger.info(f"Refreshed {len(tickers)} tickers in historical data.")
        return hist   
        
    
    def update_data(self):
        """
        Main function to refresh and update historical data.
          - Loads existing data (if any)
          - Checks for tickers needing a full refresh
          - Pulls new data from the last date (or from 2020-01-01 if no existing data)
          - Appends new data (avoiding duplicate dates)
          - Saves updated history to Feather and latest pull to CSV.

        """
        hist = self.load_historical_data()
        if hist is None or hist.empty:
            logger.info("No historical data, pulling all from 2020-01-01...")
            all_data = self.pull_data(self.tickers, start='2020-01-01')
            all_data.to_feather(self.feather_file)
            all_data.to_csv(self.csv_file, index=False)
            logger.info(f"Saved full dataset to {self.feather_file} and latest pull to {self.csv_file}.")
            return all_data
        else:
            last_date = pd.to_datetime(hist['Date']).max()
            latest_bday = pd.bdate_range(end=pd.Timestamp.today(), periods=1)[0]
            if last_date >= latest_bday:
                logger.info("Data is already up to date. No new data to pull.")
                return hist
            tickers_to_refresh = self.check_corporate_action(last_date)
            if tickers_to_refresh:
                # Replace history only for impacted tickers
                hist = self.refresh_impacted_tickers(hist, tickers_to_refresh)
            # Always pull new rows for all tickers since last_date
            start_date = (last_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            new_data = self.pull_data(self.tickers, start=start_date)
            if not new_data.empty:
                hist = pd.concat([hist, new_data], axis=0)
                hist = hist.sort_values('Date').drop_duplicates(subset=['Date'])
                logger.info(f"Appended {new_data.shape[0]} new rows to historical dataset.")
            hist.to_feather(self.feather_file)
            new_data.to_csv(self.csv_file, index=False)
            logger.info(f"Update completed. Data saved to {self.feather_file} and {self.csv_file}.")
            return hist

# --- USAGE EXAMPLE ---
# if __name__ == "__main__":
#     data_collection = DataPull('sp500_data.feather', 'sp500_latest.csv')
#     df_sp500 = data_collection.update_data()

