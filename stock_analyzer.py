"""
NSE Stock Analyzer
==================
Combined technical + fundamental analysis tool for Indian stocks (NSE/BSE),
with an optional slot to plug in an LLM (Groq / Anthropic) for AI-generated
narrative insights on top of the computed data.

Usage:
    python stock_analyzer.py RELIANCE
    python stock_analyzer.py TCS INFY HDFCBANK
    python stock_analyzer.py RELIANCE --period 1y --no-chart

Requires: yfinance, ta, pandas, matplotlib
    pip install yfinance ta pandas matplotlib
"""

import argparse
import sys
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import yfinance as yf
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class Fundamentals:
    name: str = "N/A"
    sector: str = "N/A"
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    peg_ratio: Optional[float] = None
    eps: Optional[float] = None
    book_value: Optional[float] = None
    dividend_yield: Optional[float] = None
    roe: Optional[float] = None
    debt_to_equity: Optional[float] = None
    fifty_two_wk_high: Optional[float] = None
    fifty_two_wk_low: Optional[float] = None


@dataclass
class TechnicalSnapshot:
    last_close: float = 0.0
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    ema_20: Optional[float] = None
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None
    volume_avg_20: Optional[float] = None
    last_volume: Optional[float] = None


@dataclass
class AnalysisResult:
    ticker: str
    fundamentals: Fundamentals = field(default_factory=Fundamentals)
    technicals: TechnicalSnapshot = field(default_factory=TechnicalSnapshot)
    signals: list = field(default_factory=list)
    history: Optional[pd.DataFrame] = None


# --------------------------------------------------------------------------
# Core analyzer
# --------------------------------------------------------------------------

class StockAnalyzer:
    """Fetches data and computes technical + fundamental analysis for an
    NSE-listed stock. Pass the plain symbol (e.g. 'RELIANCE'); '.NS' is
    appended automatically unless already present."""

    def __init__(self, symbol: str, period: str = "6mo"):
        self.raw_symbol = symbol.upper().strip()
        self.ticker_symbol = self.raw_symbol if self.raw_symbol.endswith((".NS", ".BO")) else f"{self.raw_symbol}.NS"
        self.period = period
        self.ticker = yf.Ticker(self.ticker_symbol)

    def fetch_history(self) -> pd.DataFrame:
        hist = self.ticker.history(period=self.period)
        if hist.empty:
            raise ValueError(f"No price data found for '{self.ticker_symbol}'. Check the symbol.")
        return hist

    def fetch_fundamentals(self) -> Fundamentals:
        info = {}
        try:
            info = self.ticker.info or {}
        except Exception:
            pass

        def pct(x):
            return round(x * 100, 2) if isinstance(x, (int, float)) else None

        return Fundamentals(
            name=info.get("longName", self.raw_symbol),
            sector=info.get("sector", "N/A"),
            market_cap=info.get("marketCap"),
            pe_ratio=info.get("trailingPE"),
            forward_pe=info.get("forwardPE"),
            peg_ratio=info.get("pegRatio"),
            eps=info.get("trailingEps"),
            book_value=info.get("bookValue"),
            dividend_yield=pct(info.get("dividendYield")),
            roe=pct(info.get("returnOnEquity")),
            debt_to_equity=info.get("debtToEquity"),
            fifty_two_wk_high=info.get("fiftyTwoWeekHigh"),
            fifty_two_wk_low=info.get("fiftyTwoWeekLow"),
        )

    def compute_technicals(self, hist: pd.DataFrame) -> TechnicalSnapshot:
        close = hist["Close"]
        volume = hist["Volume"]

        snap = TechnicalSnapshot(last_close=round(float(close.iloc[-1]), 2))

        if len(close) >= 20:
            snap.sma_20 = round(float(SMAIndicator(close, window=20).sma_indicator().iloc[-1]), 2)
            snap.ema_20 = round(float(EMAIndicator(close, window=20).ema_indicator().iloc[-1]), 2)
            bb = BollingerBands(close, window=20)
            snap.bb_upper = round(float(bb.bollinger_hband().iloc[-1]), 2)
            snap.bb_lower = round(float(bb.bollinger_lband().iloc[-1]), 2)
            snap.volume_avg_20 = round(float(volume.tail(20).mean()), 0)

        if len(close) >= 50:
            snap.sma_50 = round(float(SMAIndicator(close, window=50).sma_indicator().iloc[-1]), 2)

        if len(close) >= 200:
            snap.sma_200 = round(float(SMAIndicator(close, window=200).sma_indicator().iloc[-1]), 2)

        if len(close) >= 14:
            snap.rsi_14 = round(float(RSIIndicator(close, window=14).rsi().iloc[-1]), 2)

        if len(close) >= 26:
            macd_ind = MACD(close)
            snap.macd = round(float(macd_ind.macd().iloc[-1]), 2)
            snap.macd_signal = round(float(macd_ind.macd_signal().iloc[-1]), 2)

        snap.last_volume = float(volume.iloc[-1])
        return snap

    # ---- Rule-based signal generation -----------------------------------

    def generate_signals(self, tech: TechnicalSnapshot, fund: Fundamentals) -> list:
        signals = []

        if tech.sma_50 and tech.sma_200:
            if tech.sma_50 > tech.sma_200:
                signals.append(("bullish", "Golden trend: 50-day SMA is above 200-day SMA."))
            else:
                signals.append(("bearish", "Death-cross zone: 50-day SMA is below 200-day SMA."))

        if tech.sma_20 and tech.last_close:
            if tech.last_close > tech.sma_20:
                signals.append(("bullish", "Price is trading above its 20-day SMA (short-term strength)."))
            else:
                signals.append(("bearish", "Price is trading below its 20-day SMA (short-term weakness)."))

        if tech.rsi_14 is not None:
            if tech.rsi_14 >= 70:
                signals.append(("caution", f"RSI at {tech.rsi_14} suggests overbought conditions."))
            elif tech.rsi_14 <= 30:
                signals.append(("caution", f"RSI at {tech.rsi_14} suggests oversold conditions."))
            else:
                signals.append(("neutral", f"RSI at {tech.rsi_14} is in a neutral range."))

        if tech.macd is not None and tech.macd_signal is not None:
            if tech.macd > tech.macd_signal:
                signals.append(("bullish", "MACD is above its signal line (positive momentum)."))
            else:
                signals.append(("bearish", "MACD is below its signal line (negative momentum)."))

        if tech.bb_upper and tech.bb_lower and tech.last_close:
            if tech.last_close >= tech.bb_upper:
                signals.append(("caution", "Price is near/above the upper Bollinger Band."))
            elif tech.last_close <= tech.bb_lower:
                signals.append(("caution", "Price is near/below the lower Bollinger Band."))

        if tech.volume_avg_20 and tech.last_volume:
            if tech.last_volume > 1.5 * tech.volume_avg_20:
                signals.append(("info", "Volume is significantly above its 20-day average — increased interest."))

        if fund.pe_ratio is not None:
            if fund.pe_ratio < 15:
                signals.append(("bullish", f"P/E of {fund.pe_ratio:.1f} is on the lower/value side."))
            elif fund.pe_ratio > 40:
                signals.append(("caution", f"P/E of {fund.pe_ratio:.1f} is on the higher/growth-priced side."))

        if fund.peg_ratio is not None:
            if fund.peg_ratio < 1:
                signals.append(("bullish", f"PEG ratio of {fund.peg_ratio:.2f} suggests possible undervaluation relative to growth."))
            elif fund.peg_ratio > 2:
                signals.append(("caution", f"PEG ratio of {fund.peg_ratio:.2f} suggests possible overvaluation relative to growth."))

        if fund.roe is not None:
            if fund.roe > 15:
                signals.append(("bullish", f"ROE of {fund.roe}% indicates efficient use of equity."))
            elif fund.roe < 5:
                signals.append(("caution", f"ROE of {fund.roe}% is relatively low."))

        return signals

    def analyze(self) -> AnalysisResult:
        hist = self.fetch_history()
        fund = self.fetch_fundamentals()
        tech = self.compute_technicals(hist)
        signals = self.generate_signals(tech, fund)
        return AnalysisResult(
            ticker=self.ticker_symbol,
            fundamentals=fund,
            technicals=tech,
            signals=signals,
            history=hist,
        )


# --------------------------------------------------------------------------
# Optional: AI narrative layer (plug in Groq / Anthropic here)
# --------------------------------------------------------------------------

def generate_ai_summary(result: AnalysisResult, api_key: Optional[str] = None) -> Optional[str]:
    """
    Placeholder hook for an LLM-generated narrative summary.
    Left disabled by default so the script runs with zero API keys.
    """
    if not api_key:
        return None
    return None


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def fmt_num(x, suffix=""):
    if x is None:
        return "N/A"
    if isinstance(x, float) and abs(x) > 1e7:
        return f"{x/1e7:.2f} Cr{suffix}"
    return f"{x}{suffix}"


def print_report(result: AnalysisResult):
    f, t = result.fundamentals, result.technicals
    bar = "=" * 60
    print(f"\n{bar}\n {f.name}  ({result.ticker})\n{bar}")
    print(f"Sector: {f.sector}")
    print(f"\n-- Price & Technicals --")
    print(f"  Last Close     : Rs {t.last_close}")
    print(f"  SMA 20/50/200  : {t.sma_20} / {t.sma_50} / {t.sma_200}")
    print(f"  EMA 20         : {t.ema_20}")
    print(f"  RSI (14)       : {t.rsi_14}")
    print(f"  MACD / Signal  : {t.macd} / {t.macd_signal}")
    print(f"  Bollinger Band : {t.bb_lower} - {t.bb_upper}")
    print(f"  Volume (last)  : {fmt_num(t.last_volume)}  | 20d avg: {fmt_num(t.volume_avg_20)}")

    print(f"\n-- Fundamentals --")
    print(f"  Market Cap     : {fmt_num(f.market_cap)}")
    print(f"  P/E (TTM/Fwd)  : {f.pe_ratio} / {f.forward_pe}")
    print(f"  PEG Ratio      : {f.peg_ratio}")
    print(f"  EPS            : {f.eps}")
    print(f"  Book Value     : {f.book_value}")
    print(f"  Dividend Yield : {f.dividend_yield}%")
    print(f"  ROE            : {f.roe}%")
    print(f"  Debt/Equity    : {f.debt_to_equity}")
    print(f"  52wk High/Low  : {f.fifty_two_wk_high} / {f.fifty_two_wk_low}")

    print(f"\n-- Signals --")
    icon = {"bullish": "[+]", "bearish": "[-]", "caution": "[!]", "neutral": "[=]", "info": "[i]"}
    for kind, msg in result.signals:
        print(f"  {icon.get(kind, '-')} {msg}")

    bullish = sum(1 for k, _ in result.signals if k == "bullish")
    bearish = sum(1 for k, _ in result.signals if k == "bearish")
    print(f"\n  Overall tilt: {bullish} bullish vs {bearish} bearish signal(s).")
    print(f"{bar}\n")
    print("Note: This is an educational/analytical tool, not investment advice.")


def plot_chart(result: AnalysisResult, out_path: str):
    hist = result.history
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)

    ax1.plot(hist.index, hist["Close"], label="Close", color="#4da6ff", linewidth=1.5)
    if len(hist) >= 20:
        ax1.plot(hist.index, hist["Close"].rolling(20).mean(), label="SMA 20", color="#ffb84d", linewidth=1)
    if len(hist) >= 50:
        ax1.plot(hist.index, hist["Close"].rolling(50).mean(), label="SMA 50", color="#ff6666", linewidth=1)
    ax1.set_title(f"{result.fundamentals.name} ({result.ticker})", fontsize=13, color="white")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_facecolor("#1e1e2e")

    ax2.bar(hist.index, hist["Volume"], color="#7a7aff", alpha=0.7)
    ax2.set_ylabel("Volume", color="white")
    ax2.set_facecolor("#1e1e2e")

    fig.patch.set_facecolor("#1e1e2e")
    for ax in (ax1, ax2):
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#444")

    plt.tight_layout()
    plt.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="NSE stock technical + fundamental analyzer")
    parser.add_argument("symbols", nargs="+", help="Stock symbols, e.g. RELIANCE TCS INFY")
    parser.add_argument("--period", default="6mo", help="History period: 1mo,3mo,6mo,1y,2y,5y (default 6mo)")
    parser.add_argument("--no-chart", action="store_true", help="Skip saving chart image")
    parser.add_argument("--outdir", default=".", help="Directory to save charts")
    args = parser.parse_args()

    for symbol in args.symbols:
        try:
            analyzer = StockAnalyzer(symbol, period=args.period)
            result = analyzer.analyze()
            print_report(result)

            if not args.no_chart:
                out_path = f"{args.outdir}/{result.ticker.replace('.', '_')}_chart.png"
                plot_chart(result, out_path)
                print(f"Chart saved to: {out_path}\n")

        except Exception as e:
            print(f"\n[ERROR] Could not analyze '{symbol}': {e}\n", file=sys.stderr)


if __name__ == "__main__":
    main()