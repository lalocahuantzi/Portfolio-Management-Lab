import pandas as pd
import yfinance as yf
import numpy as np
from io import BytesIO, StringIO
from urllib.request import urlopen
from zipfile import ZipFile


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


def download_french_factors(url):
    '''
    Downloads a daily factor file from the Kenneth French Data Library.

    Parameters
    --------------------
    url : str
        Address of the zipped csv file with daily factor returns.

    Returns
    --------------------
    pd.DataFrame
        Daily factor returns in decimals (columns=factors, index=dates).
    '''
    with urlopen(url) as response:
        zipped = ZipFile(BytesIO(response.read()))
    lines = zipped.read(zipped.namelist()[0]).decode("latin1").splitlines()

    # The file has text before and after the table: keep only the rows that start with a date (YYYYMMDD)
    is_data = [line.strip()[:8].isdigit() for line in lines]
    header = lines[is_data.index(True) - 1] # The column names are in the row before the first date
    rows = [line for line, keep in zip(lines, is_data) if keep]

    factors = pd.read_csv(StringIO("\n".join([header] + rows)), index_col=0)
    factors.index = pd.to_datetime(factors.index.astype(str).str.strip(), format="%Y%m%d")
    factors.index.name = "Date"
    factors.columns = factors.columns.str.strip()

    return factors.replace([-99.99, -999], np.nan) / 100 # Missing values are coded as -99.99 or -999; percent -> decimal