#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 24 17:20:56 2026

@author: drashtigehlot
"""

import random
import threading
import time
import pandas as pd
from ibapi.client import EClient
from ibapi.contract import Contract
from ibapi.wrapper import EWrapper


class HYGDataApp(EWrapper, EClient):
    def __init__(self):
        EClient.__init__(self, self)
        self.data = []
        self.data_received = threading.Event()

    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        # Ignore harmless informational status codes (2104, 2106, 2158, etc.)
        if errorCode not in (2104, 2106, 2107, 2158):
            print(f"Error {reqId} | Code {errorCode}: {errorString}")

    def historicalData(self, reqId, bar):
        self.data.append({
            "Date": bar.date,
            "Open": bar.open,
            "High": bar.high,
            "Low": bar.low,
            "Close": bar.close,
            "Volume": bar.volume,
        })

    def historicalDataEnd(self, reqId, start, end):
        print(f"Data download complete. Range received: {start} to {end}")
        self.data_received.set()


def main():
    app = HYGDataApp()

    # Standard TWS live port is 7496 (paper: 7497; IB Gateway live: 4001, paper: 4002)
    host = "127.0.0.1"
    port = 7497
    client_id = random.randint(1000, 9999)

    print(f"Connecting to IBKR on {host}:{port} with clientId={client_id}...")
    app.connect(host, port, client_id)

    # Start the socket listener in a background thread
    api_thread = threading.Thread(target=app.run, daemon=True)
    api_thread.start()

    # Wait briefly for connection to establish
    time.sleep(1)

    # Define HYG ETF contract
    contract = Contract()
    contract.symbol = "XLP"
    contract.secType = "STK"
    contract.exchange = "SMART"
    contract.currency = "USD"
    contract.primaryExchange = "ARCA"

    # Request daily historical bars using ADJUSTED_LAST
    # Note: endDateTime MUST be an empty string "" when using ADJUSTED_LAST
    print("Requesting HYG daily historical data (duration: 30 Y)...")
    app.reqHistoricalData(
        reqId=1,
        contract=contract,
        endDateTime="",
        durationStr="30 Y",
        barSizeSetting="1 day",
        whatToShow="ADJUSTED_LAST",
        useRTH=1,
        formatDate=1,
        keepUpToDate=False,
        chartOptions=[],
    )

    # Wait up to 60 seconds for data to finish downloading
    completed = app.data_received.wait(timeout=60)
    app.disconnect()

    if not completed or not app.data:
        print("Timed out or no data received. Verify TWS/Gateway is running and API is enabled.")
        return

    # Convert to pandas DataFrame and save to CSV
    df = pd.DataFrame(app.data)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    df = df.sort_values("Date").reset_index(drop=True)

    output_file = "XLP_daily_adjusted_last.csv"
    df.to_csv(output_file, index=False)

    print(f"\nSaved {len(df)} rows to {output_file}")
    print(df.head(5))
    print(df.tail(5))


if __name__ == "__main__":
    main()