import pandas as pd
import yfinance as yf
import numpy as np

def download_prices(tickers, price_data, start_date, end_date):
    '''
    Downloads historical price data for multiple securities using Yahoo Finance.
    
    Parameters
    --------------------
        tickers : list[str]
            The list of securities from which we are going to obtain their closing prices.
        price_data: str
        	The type of pricing data to extract, the valid options are:
        	- 'Close'
        	- 'Open'
        	- 'High'
        	- 'Low'
        	- 'Volume'
        start_date : datetime.datetime
            Starting date for the historical prices
        end_date : datetime.datetime
            Final date for the historical prices

    Returns
    --------------------
        pd.DataFrame:
            DataFrame containing the adjusted closing prices of each security.
            Columns correspond to ticker symbols, index corresponds to dates.
    '''

    valid_price_data = ["Close","Open","Low","High","Volume"]
    if price_data not in valid_price_data:
        raise ValueError(f"price_data must be one of {valid_price_data}, instead got '{price_data}'")
    
    # Normalize tickers (Input normalization -> list)
    if isinstance(tickers, str):
        tickers_list = [tickers]
    else:
        tickers_list = list(tickers)
    
    # Single download call
    raw = yf.download(
        tickers_list,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",  # keeps consistent structure across versions
    )

    if raw.empty:
        return pd.DataFrame()

    # When multiple tickers -> Columns are MultiIndex (Field, Ticker)
    # When single ticker -> Columns are single level (Field)
    if isinstance(raw.columns, pd.MultiIndex):
        if price_data not in raw.columns.get_level_values(0):
            return pd.DataFrame()
        prices = raw[price_data].copy()
    else:
        if price_data not in raw.columns:
            return pd.DataFrame()
        prices = raw[[price_data]].copy()
        prices.columns = tickers_list  # Rename columns to tickers

    # Ensure consistent column order & only requested tickers
    prices = prices.reindex(columns=tickers_list)

    return prices





