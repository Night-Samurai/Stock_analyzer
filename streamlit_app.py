"""
NSE Stock Analyzer — Streamlit Frontend
========================================
Web UI on top of stock_analyzer.py. Run with:

    streamlit run streamlit_app.py

Requires: streamlit, yfinance, ta, pandas, matplotlib, plotly
    pip install streamlit yfinance ta pandas matplotlib plotly
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stock_analyzer import StockAnalyzer, AnalysisResult

# --------------------------------------------------------------------------
# Page config + dark theme styling
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="NSE Stock Analyzer",
    page_icon="",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0e0e16; }
    .metric-card {
        background: #1a1a2e;
        border: 1px solid #2a2a40;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .signal-bullish { color: #4ade80; }
    .signal-bearish { color: #f87171; }
    .signal-caution { color: #fbbf24; }
    .signal-neutral { color: #94a3b8; }
    .signal-info    { color: #60a5fa; }
    h1, h2, h3 { color: #e5e7eb; }
    </style>
    """,
    unsafe_allow_html=True,
)

SIGNAL_CLASS = {
    "bullish": "signal-bullish",
    "bearish": "signal-bearish",
    "caution": "signal-caution",
    "neutral": "signal-neutral",
    "info": "signal-info",
}
SIGNAL_ICON = {
    "bullish": "🟢",
    "bearish": "🔴",
    "caution": "🟡",
    "neutral": "⚪",
    "info": "🔵",
}

# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------

NSE_SYMBOLS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "ITC",
    "HINDUNILVR", "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK", "ASIANPAINT",
    "MARUTI", "TITAN", "SUNPHARMA", "WIPRO", "ULTRACEMCO", "NESTLEIND",
    "BAJFINANCE", "HCLTECH", "ADANIENT", "TATAMOTORS", "TATASTEEL",
    "POWERGRID", "NTPC", "ONGC", "COALINDIA", "M&M", "TECHM",
]

st.sidebar.title("Controls")
symbols = st.sidebar.multiselect(
    "NSE Symbols",
    options=NSE_SYMBOLS,
    default=["RELIANCE", "TCS", "INFY"],
    help="Pick one or more NSE-listed stocks to analyze",
)
custom_symbol = st.sidebar.text_input(
    "Add a custom symbol (optional)",
    value="",
    help="Type any other NSE symbol not in the list above, e.g. ZOMATO",
)
if custom_symbol.strip():
    symbols = symbols + [custom_symbol.strip().upper()]

period = st.sidebar.selectbox(
    "History period",
    ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
    index=2,
)
run_btn = st.sidebar.button("Analyze", type="primary", use_container_width=True)

st.title(" NSE Stock Analyzer")
st.caption("Technical + fundamental analysis for Indian stocks — educational tool, not investment advice.")


# --------------------------------------------------------------------------
# Chart builder (interactive plotly, dark themed)
# --------------------------------------------------------------------------

def build_plotly_chart(result: AnalysisResult):
    hist = result.history
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
        vertical_spacing=0.04,
    )

    fig.add_trace(go.Candlestick(
        x=hist.index, open=hist["Open"], high=hist["High"],
        low=hist["Low"], close=hist["Close"], name="Price",
        increasing_line_color="#4ade80", decreasing_line_color="#f87171",
    ), row=1, col=1)

    if len(hist) >= 20:
        fig.add_trace(go.Scatter(
            x=hist.index, y=hist["Close"].rolling(20).mean(),
            name="SMA 20", line=dict(color="#fbbf24", width=1.3),
        ), row=1, col=1)
    if len(hist) >= 50:
        fig.add_trace(go.Scatter(
            x=hist.index, y=hist["Close"].rolling(50).mean(),
            name="SMA 50", line=dict(color="#60a5fa", width=1.3),
        ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=hist.index, y=hist["Volume"], name="Volume",
        marker_color="#7a7aff", opacity=0.6,
    ), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e0e16",
        plot_bgcolor="#0e0e16",
        height=550,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
    )
    return fig


# --------------------------------------------------------------------------
# Result rendering
# --------------------------------------------------------------------------

def render_result(result: AnalysisResult):
    f, t = result.fundamentals, result.technicals

    st.subheader(f"{f.name}  ·  {result.ticker}")
    st.caption(f"Sector: {f.sector}")

    # Key metrics row
    cols = st.columns(5)
    cols[0].metric(
        "Last Close", f"₹{t.last_close}",
        help="The most recent closing price of the stock.",
    )
    cols[1].metric(
        "RSI (14)", t.rsi_14 if t.rsi_14 is not None else "N/A",
        help="Relative Strength Index (14-day). Measures momentum on a 0-100 scale. "
             "Above 70 is generally considered overbought, below 30 oversold.",
    )
    cols[2].metric(
        "P/E (TTM)", f.pe_ratio if f.pe_ratio is not None else "N/A",
        help="Price-to-Earnings ratio (trailing twelve months). Price divided by earnings "
             "per share — a lower P/E can indicate a cheaper valuation relative to earnings, "
             "but should be compared within the same sector.",
    )
    cols[3].metric(
        "ROE", f"{f.roe}%" if f.roe is not None else "N/A",
        help="Return on Equity. Measures how efficiently the company generates profit "
             "from shareholders' equity. Higher is generally better.",
    )
    cols[4].metric(
        "Dividend Yield", f"{f.dividend_yield}%" if f.dividend_yield is not None else "N/A",
        help="Annual dividend payout as a percentage of the current share price.",
    )

    # Chart
    st.plotly_chart(build_plotly_chart(result), use_container_width=True)

    # Two-column details: technicals & fundamentals
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Technicals**", help=(
            "SMA/EMA: average price over N days, used to spot trend direction. "
            "MACD: momentum indicator comparing two moving averages. "
            "Bollinger Bands (BB): a volatility range around the price."
        ))
        st.table({
            "Metric": ["SMA 20", "SMA 50", "SMA 200", "EMA 20", "MACD", "MACD Signal", "BB Upper", "BB Lower"],
            "Value": [t.sma_20, t.sma_50, t.sma_200, t.ema_20, t.macd, t.macd_signal, t.bb_upper, t.bb_lower],
        })
    with c2:
        st.markdown("**Fundamentals**", help=(
            "Market Cap: total value of the company. PEG: P/E adjusted for growth rate. "
            "EPS: profit per share. Book Value: net asset value per share. "
            "Debt/Equity: how leveraged the company is."
        ))
        st.table({
            "Metric": ["Market Cap", "Forward P/E", "PEG Ratio", "EPS", "Book Value", "Debt/Equity", "52wk High", "52wk Low"],
            "Value": [f.market_cap, f.forward_pe, f.peg_ratio, f.eps, f.book_value, f.debt_to_equity, f.fifty_two_wk_high, f.fifty_two_wk_low],
        })

    # Signals
    st.markdown("**Signals**")
    for kind, msg in result.signals:
        css_class = SIGNAL_CLASS.get(kind, "")
        icon = SIGNAL_ICON.get(kind, "•")
        st.markdown(f"{icon} <span class='{css_class}'>{msg}</span>", unsafe_allow_html=True)

    bullish = sum(1 for k, _ in result.signals if k == "bullish")
    bearish = sum(1 for k, _ in result.signals if k == "bearish")
    st.info(f"Overall tilt: **{bullish} bullish** vs **{bearish} bearish** signal(s).")

    st.divider()


# --------------------------------------------------------------------------
# Main flow
# --------------------------------------------------------------------------

if run_btn or symbols:
    if not symbols:
        st.warning("Select at least one NSE symbol in the sidebar.")
    else:
        tabs = st.tabs(symbols)
        for tab, symbol in zip(tabs, symbols):
            with tab:
                with st.spinner(f"Fetching & analyzing {symbol}..."):
                    try:
                        analyzer = StockAnalyzer(symbol, period=period)
                        result = analyzer.analyze()
                        render_result(result)
                    except Exception as e:
                        st.error(f"Could not analyze '{symbol}': {e}")

st.sidebar.markdown("---")
st.sidebar.caption("Educational/analytical tool — not investment advice.")