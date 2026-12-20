"""Stock Signal Pro · v6.4.1 FULL (original product + correctness only)
   · SAME PURPOSE as original v6: 8-tab app, staged NSE+BSE scanner, Filter 1/2,
     Master Chart, Period Consensus, 91 strategies, 22 Gurus, Alpha/Beta
   · NOT the minimal New_20Dec rewrite (that dropped staged scanner / filters /
     period consensus / full tabs — scope error, discarded)

   Feature set preserved from original:
     - Tabs: Master Chart · Overview · Period Consensus · Alpha/Beta ·
             91 Strategies · 22 Guru · Charts · Scanner
     - Stage-1 technical batch scan + Stage-2 deep (fundamentals+gurus+α/β)
     - Filter 2 industry gate + Filter 1 strict + full Stage-2 table
     - Global indices marquee · ticker tape · theme toggle
     - 91 strategies (59 Tech + 22 Guru + 10 Alpha/Beta) via STRAT_LIBRARY

   Correctness-only changes vs original v6:
     - _cl NaN-safe (NaN → neutral, not 1.0)
     - tfs() per-call-site widget keys, no index= state fight
     - _AB_CACHE → session_state + bounded process fallback
     - inject_fundamentals() + run_all(fund=...) Guru injection contract
     - stronger NSE/BSE User-Agent
     - max_dd zero-guard; Alpha (Jensen) definition documented
     - Chandelier Exit semantic note; sc_master exactly once (NaN-safe)
"""
import streamlit as st, yfinance as yf, pandas as pd, numpy as np
import plotly.graph_objects as pgo
from plotly.subplots import make_subplots
from datetime import datetime, time as dtime, timedelta, timezone
import io, re, requests, warnings, logging, time as _time

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    SK_OK = True
except ImportError:
    SK_OK = False
try:
    from xgboost import XGBRegressor
    XGB_OK = True
except ImportError:
    XGB_OK = False

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

st.set_page_config(page_title="Stock Signal Pro", page_icon="📈",
                    layout="wide", initial_sidebar_state="expanded")

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# ═══ THEME PALETTE ═══
def _theme_palette(theme):
    if theme == "dark":
        return {"bg": "#0b0e11", "bg_elevated": "#131722", "bg_card": "#1a1f2e",
                "bg_hover": "#232838", "border": "#2a2e39", "border_subtle": "#1e222d",
                "text": "#d1d4dc", "text_bright": "#ffffff", "text_muted": "#787b86",
                "text_dim": "#5d606b", "accent": "#2962ff", "accent_hover": "#1e53e5",
                "green": "#26a69a", "green_bright": "#00c853", "red": "#ef5350",
                "red_bright": "#ff5252", "amber": "#ffb74d", "purple": "#7c3aed",
                "shadow": "0 4px 20px rgba(0,0,0,0.4)"}
    return {"bg": "#f7f9fc", "bg_elevated": "#ffffff", "bg_card": "#ffffff",
            "bg_hover": "#f0f3f8", "border": "#e2e7ee", "border_subtle": "#eef1f6",
            "text": "#1a1f2e", "text_bright": "#000000", "text_muted": "#6b7280",
            "text_dim": "#9ca3af", "accent": "#1a5cd6", "accent_hover": "#1548a8",
            "green": "#00a651", "green_bright": "#00c853", "red": "#d32f2f",
            "red_bright": "#f44336", "amber": "#f59e0b", "purple": "#7c3aed",
            "shadow": "0 4px 20px rgba(0,0,0,0.08)"}

def _chart_layout():
    try:
        p = _theme_palette(st.session_state.get("theme", "dark"))
        text_color = p.get("text", "#d1d4dc")
    except Exception:
        text_color = "#d1d4dc"
    is_dark = st.session_state.get("theme", "dark") == "dark"
    return {"template": "plotly_dark" if is_dark else "plotly_white",
            "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "Inter, Manrope, Trebuchet MS, Roboto, sans-serif",
                     "color": text_color, "size": 12}}

def _grid_color():
    try: return _theme_palette(st.session_state.get("theme", "dark"))["border_subtle"]
    except Exception: return "#1e222d"

def _candle_colors():
    try:
        p = _theme_palette(st.session_state.get("theme", "dark"))
        return {"inc": p["green"], "dec": p["red"]}
    except Exception:
        return {"inc": "#26a69a", "dec": "#ef5350"}

def apply_theme():
    p = _theme_palette(st.session_state.theme)
    st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
:root {{
  --bg: {p['bg']}; --bg-elevated: {p['bg_elevated']}; --bg-card: {p['bg_card']};
  --bg-hover: {p['bg_hover']}; --border: {p['border']}; --border-subtle: {p['border_subtle']};
  --text: {p['text']}; --text-bright: {p['text_bright']}; --text-muted: {p['text_muted']};
  --text-dim: {p['text_dim']}; --accent: {p['accent']}; --accent-hover: {p['accent_hover']};
  --green: {p['green']}; --green-bright: {p['green_bright']};
  --red: {p['red']}; --red-bright: {p['red_bright']};
  --amber: {p['amber']}; --purple: {p['purple']}; --shadow: {p['shadow']};
  --radius: 10px; --radius-sm: 6px;
  --font-ui: 'Inter', 'Manrope', -apple-system, BlinkMacSystemFont, 'Trebuchet MS', Roboto, Ubuntu, sans-serif;
  --font-mono: 'JetBrains Mono', 'IBM Plex Mono', 'Roboto Mono', 'SF Mono', Menlo, Monaco, Consolas, monospace;
}}
* {{ box-sizing: border-box; }}
html, body, [class*="css"] {{ font-family: var(--font-ui); background: var(--bg) !important;
  color: var(--text) !important; -webkit-font-smoothing: antialiased; }}
.stApp {{ background: var(--bg) !important; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent !important; z-index: 100; }}
.block-container {{ padding: .8rem 1.2rem !important; max-width: 1600px !important; }}
section[data-testid="stSidebar"] {{ background: var(--bg-elevated) !important; border-right: 1px solid var(--border) !important; }}
section[data-testid="stSidebar"] * {{ color: var(--text) !important; }}
section[data-testid="stSidebar"] .stButton > button {{ background: transparent !important;
  border: 1px solid var(--border) !important; color: var(--text) !important;
  text-align: left !important; font-size: .82rem !important; padding: .55rem .8rem !important;
  width: 100% !important; border-radius: var(--radius-sm) !important; }}
section[data-testid="stSidebar"] .stButton > button:hover {{ background: var(--bg-hover) !important; border-color: var(--accent) !important; }}
.card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1rem; margin-bottom: .8rem; }}
.metric-card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: .75rem .85rem; transition: all .15s; }}
.metric-card:hover {{ border-color: var(--accent); background: var(--bg-hover); }}
.metric-card .mlabel {{ font-size: .68rem; color: var(--text-muted); text-transform: uppercase; font-weight: 700; letter-spacing: .06em; }}
.metric-card .mvalue {{ font-size: 1.3rem; font-weight: 700; font-family: var(--font-mono);
  font-variant-numeric: tabular-nums; letter-spacing: -.02em; color: var(--text-bright);
  margin: .25rem 0 0; line-height: 1.1; }}
.metric-card .msub {{ font-size: .72rem; color: var(--text-muted); margin-top: .15rem; }}
.metric-card .msub.pos {{ color: var(--green); font-weight: 700; }}
.metric-card .msub.neg {{ color: var(--red); font-weight: 700; }}
.pill {{ display: inline-flex; align-items: center; gap: .3rem; padding: .28rem .75rem; border-radius: 999px; font-weight: 700; font-size: .75rem; white-space: nowrap; }}
.pill-sb {{ background: var(--green-bright); color: #fff; }}
.pill-b  {{ background: rgba(38,166,154,.18); color: var(--green); border: 1px solid var(--green); }}
.pill-h  {{ background: rgba(41,98,255,.15); color: var(--accent); border: 1px solid var(--accent); }}
.pill-s  {{ background: rgba(239,83,80,.18); color: var(--red); border: 1px solid var(--red); }}
.pill-ss {{ background: var(--red-bright); color: #fff; }}
.period-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: .7rem; margin: .8rem 0; }}
.period-card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: .8rem .6rem; text-align: center; }}
.period-card .plabel {{ font-size: .68rem; color: var(--text-muted); text-transform: uppercase; font-weight: 700; letter-spacing: .05em; }}
.period-card .pvalue {{ font-size: 1.15rem; font-weight: 800; font-family: var(--font-mono); font-variant-numeric: tabular-nums; margin: .3rem 0; }}
.period-card .psub {{ font-size: .68rem; color: var(--text-muted); }}
.tkrw {{ overflow: hidden; background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: .4rem 0; margin-bottom: .8rem; }}
.tkr {{ display: inline-flex; white-space: nowrap; animation: sl 60s linear infinite; }}
@keyframes sl {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(-50%); }} }}
.tk {{ display: inline-flex; gap: .35rem; margin: 0 1rem; font-size: .76rem; font-weight: 600; font-family: var(--font-mono); font-variant-numeric: tabular-nums; letter-spacing: -.02em; }}
.tk .sym {{ color: var(--text-bright); font-weight: 700; }}
.tk .px {{ color: var(--text-muted); }}
.tk.up .chg {{ color: var(--green); }}
.tk.dn .chg {{ color: var(--red); }}
@keyframes gsl {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(-50%); }} }}
.gidxw {{ overflow: hidden; position: relative; background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: .45rem 0; margin-bottom: .8rem; }}
.gidxw::before {{ content: "🌍 GLOBAL"; position: absolute; left: 0; top: 0; bottom: 0; z-index: 2; padding: 0 .9rem; display: flex; align-items: center; background: linear-gradient(90deg, var(--bg-elevated) 70%, transparent); font-size: .62rem; font-weight: 800; letter-spacing: .08em; color: var(--text-muted); pointer-events: none; }}
.gidx {{ display: inline-flex; white-space: nowrap; animation: gsl 75s linear infinite; }}
.gi {{ display: inline-flex; gap: .4rem; align-items: center; margin: 0 1.2rem; font-size: .78rem; font-weight: 600; font-family: var(--font-mono); font-variant-numeric: tabular-nums; letter-spacing: -.02em; }}
.gi .flag {{ font-size: .95rem; }}
.gi .nm {{ color: var(--text-bright); font-weight: 700; font-family: var(--font-ui); letter-spacing: 0; }}
.gi .px {{ color: var(--text-muted); }}
.gi .chg {{ font-weight: 700; }}
.gi.up .chg {{ color: var(--green); }}
.gi.dn .chg {{ color: var(--red); }}
.gi .sent {{ font-size: .64rem; padding: .1rem .4rem; border-radius: 4px; font-weight: 700; text-transform: uppercase; letter-spacing: .03em; }}
.gi.up .sent {{ background: rgba(0,200,83,.15); color: var(--green); }}
.gi.dn .sent {{ background: rgba(255,82,82,.15); color: var(--red); }}
.gi.nt .sent {{ background: rgba(120,123,134,.15); color: var(--text-muted); }}
.guru-card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1rem 1.1rem; margin-bottom: .8rem; }}
.guru-card:hover {{ border-color: var(--accent); box-shadow: var(--shadow); }}
.guru-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: .6rem; }}
.guru-name {{ font-size: 1rem; font-weight: 800; color: var(--text-bright); }}
.guru-tag {{ font-size: .68rem; color: var(--text-muted); text-transform: uppercase; font-weight: 700; letter-spacing: .06em; }}
.master-panel {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1rem; margin-bottom: .8rem; }}
.prediction-box {{ background: var(--bg-elevated); border: 2px solid var(--border); border-radius: var(--radius); padding: 1rem 1.2rem; margin-top: .8rem; }}
.prediction-label {{ font-size: .72rem; color: var(--text-muted); text-transform: uppercase; font-weight: 700; letter-spacing: .08em; margin-bottom: .4rem; }}
.prediction-value {{ font-size: 1.8rem; font-weight: 800; font-family: var(--font-mono); letter-spacing: -.02em; line-height: 1.1; }}
.prediction-sub {{ font-size: .82rem; color: var(--text-muted); margin-top: .4rem; }}
.signal-row {{ display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: .5rem; padding: .5rem .7rem; border-bottom: 1px solid var(--border-subtle); font-size: .8rem; align-items: center; }}
.signal-row:last-child {{ border-bottom: none; }}
.signal-row .sr-date {{ font-family: var(--font-mono); color: var(--text-muted); font-size: .74rem; }}
.signal-row .sr-type {{ font-weight: 700; }}
.signal-row .sr-type.buy {{ color: var(--green); }}
.signal-row .sr-type.sell {{ color: var(--red); }}
.signal-row .sr-price {{ font-family: var(--font-mono); font-weight: 700; color: var(--text-bright); text-align: right; font-variant-numeric: tabular-nums; }}
.signal-row .sr-pnl {{ font-family: var(--font-mono); font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; }}
.signal-row .sr-pnl.pos {{ color: var(--green); }}
.signal-row .sr-pnl.neg {{ color: var(--red); }}
.breakdown-table {{ width: 100%; border-collapse: collapse; font-size: .82rem; }}
.breakdown-table th {{ text-align: left; padding: .55rem .7rem; font-size: .68rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: .05em; font-weight: 700; border-bottom: 1px solid var(--border); }}
.breakdown-table td {{ padding: .55rem .7rem; border-bottom: 1px solid var(--border-subtle); }}
.breakdown-table td.num {{ font-family: var(--font-mono); text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }}
.breakdown-table td.state-bullish {{ color: var(--green); font-weight: 700; }}
.breakdown-table td.state-bearish {{ color: var(--red); font-weight: 700; }}
.breakdown-table td.state-neutral {{ color: var(--text-muted); font-weight: 700; }}
.breakdown-table tr.total-row {{ background: var(--bg-hover); font-weight: 800; border-top: 2px solid var(--border); }}
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; background: var(--bg-elevated); padding: 4px; border-radius: var(--radius-sm); border: 1px solid var(--border); overflow-x: auto; margin-bottom: .8rem; }}
.stTabs [data-baseweb="tab"] {{ background: transparent; border-radius: var(--radius-sm); color: var(--text-muted); padding: 7px 12px; font-weight: 600; font-size: .82rem; white-space: nowrap; border: none; }}
.stTabs [aria-selected="true"] {{ background: var(--accent) !important; color: #fff !important; }}
.stButton > button {{ background: var(--accent) !important; color: #fff !important; border: none !important; border-radius: var(--radius-sm) !important; font-weight: 600 !important; padding: .45rem 1rem !important; }}
.stButton > button:hover {{ background: var(--accent-hover) !important; }}
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div, .stTextArea textarea, .stNumberInput input {{ background: var(--bg) !important; border: 1px solid var(--border) !important; border-radius: var(--radius-sm) !important; color: var(--text) !important; }}
.stDataFrame {{ border: 1px solid var(--border); border-radius: var(--radius); }}
h1, h2, h3, h4, h5 {{ color: var(--text-bright) !important; font-weight: 700 !important; }}
.page-title {{ font-size: 1.4rem; font-weight: 800; color: var(--text-bright); margin: .3rem 0 .2rem 0; letter-spacing: -.02em; }}
.page-sub {{ font-size: .82rem; color: var(--text-muted); margin-bottom: .9rem; }}
@media (max-width: 900px) {{ .period-grid {{ grid-template-columns: repeat(3, 1fr); }} .signal-row {{ grid-template-columns: 1fr 1fr 1fr; }} .signal-row .sr-pnl {{ display: none; }} }}
@media (max-width: 600px) {{ .period-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>""", unsafe_allow_html=True)

apply_theme()

def theme_toggle_button():
    is_dark = st.session_state.theme == "dark"
    if st.button("☀️ Light" if is_dark else "🌙 Dark",
                 key="theme_toggle_btn", use_container_width=True):
        st.session_state.theme = "light" if is_dark else "dark"
        st.rerun()

# ═══ TIMEFRAMES ═══
TF = [("1H", {"p": "5d", "i": "1h", "d": None}), ("1D", {"p": "1d", "i": "5m", "d": None}),
      ("2D", {"p": "5d", "i": "15m", "d": 2}), ("5D", {"p": "5d", "i": "30m", "d": None}),
      ("15D", {"p": "1mo", "i": "1h", "d": 15}), ("30D", {"p": "1mo", "i": "1d", "d": None}),
      ("2M", {"p": "3mo", "i": "1d", "d": 60}), ("3M", {"p": "3mo", "i": "1d", "d": None}),
      ("6M", {"p": "6mo", "i": "1d", "d": None}), ("1Y", {"p": "1y", "i": "1d", "d": None}),
      ("2Y", {"p": "2y", "i": "1wk", "d": None}), ("5Y", {"p": "5y", "i": "1wk", "d": None}),
      ("Max", {"p": "max", "i": "1mo", "d": None})]

def tfs(key="m"):
    """Timeframe selector with per-call-site widget keys.

    Correct Streamlit pattern (v6.3.2):
      - Unique widget key per call site: ``tf_dd_{key}`` — avoids
        DuplicateWidgetID when tfs() is rendered more than once on a page.
      - No ``index=`` argument — never fight the widget's own session state.
      - Shared mirror ``tf_sel`` is updated after the widget runs so chart
        titles / other readers still see the active timeframe.

    Init order: first visit seeds the widget key from ``tf_sel`` (or "1Y").
    Subsequent reruns let the widget own its value exclusively.
    """
    labels = [t[0] for t in TF]
    widget_key = f"tf_dd_{key}"
    if widget_key not in st.session_state:
        preferred = st.session_state.get("tf_sel", "1Y")
        st.session_state[widget_key] = preferred if preferred in labels else "1Y"
    st.selectbox("Timeframe", labels, key=widget_key,
                 label_visibility="collapsed")
    sel = st.session_state[widget_key]
    st.session_state.tf_sel = sel  # shared mirror for titles / non-widget readers
    return sel

# ═══ PERIODS ═══
PERIODS = {
    "1D": {"lookback": 15,  "weight": 0.05, "label": "1 Day",    "min_bars": 10},
    "1M": {"lookback": 22,  "weight": 0.10, "label": "1 Month",  "min_bars": 15},
    "3M": {"lookback": 66,  "weight": 0.20, "label": "3 Months", "min_bars": 40},
    "6M": {"lookback": 132, "weight": 0.25, "label": "6 Months", "min_bars": 80},
    "1Y": {"lookback": 264, "weight": 0.40, "label": "1 Year",   "min_bars": 150},
}

# ═══ GLOBAL INDICES (BATCHED) ═══
GI = [("Dow Jones", "^DJI", "🇺🇸"), ("S&P 500", "^GSPC", "🇺🇸"), ("Nasdaq", "^IXIC", "🇺🇸"),
      ("FTSE", "^FTSE", "🇬🇧"), ("DAX", "^GDAXI", "🇩🇪"), ("CAC", "^FCHI", "🇫🇷"),
      ("Nifty 50", "^NSEI", "🇮🇳"), ("Nikkei 225", "^N225", "🇯🇵"),
      ("Hang Seng", "^HSI", "🇭🇰"), ("Straits Times", "^STI", "🇸🇬"),
      ("Shanghai", "000001.SS", "🇨🇳"), ("KOSPI", "^KS11", "🇰🇷")]

def _sentiment_label(pct):
    if pct >= 1.0: return "Very Bullish"
    if pct >= 0.3: return "Bullish"
    if pct <= -1.0: return "Very Bearish"
    if pct <= -0.3: return "Bearish"
    return "Neutral"

@st.cache_data(ttl=60, show_spinner=False)
def global_indices():
    out = []
    try:
        syms = [s for _, s, _ in GI]
        data = yf.download(syms, period="5d", progress=False, auto_adjust=True,
                            group_by="ticker", threads=True)
        multi = isinstance(data.columns, pd.MultiIndex)
        for n, s, flag in GI:
            try:
                if multi:
                    if s not in data.columns.get_level_values(0): continue
                    close = data[s]["Close"].dropna()
                else:
                    close = data["Close"].dropna()
                if len(close) < 2: continue
                last = float(close.iloc[-1]); prev = float(close.iloc[-2])
                chg = last - prev; pct = (chg / prev) * 100 if prev else 0.0
                out.append({"n": n, "flag": flag, "l": last, "chg": chg, "c": pct,
                             "sent": _sentiment_label(pct)})
            except Exception as e:
                logging.warning(f"global_indices {s}: {e}")
    except Exception as e:
        logging.warning(f"global_indices batch failed: {e}")
        for n, s, flag in GI:
            try:
                d = yf.download(s, period="5d", progress=False, auto_adjust=True)
                if d is None or d.empty: continue
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                last = float(d["Close"].iloc[-1]); prev = float(d["Close"].iloc[-2])
                chg = last - prev; pct = (chg / prev) * 100 if prev else 0.0
                out.append({"n": n, "flag": flag, "l": last, "chg": chg, "c": pct,
                             "sent": _sentiment_label(pct)})
            except Exception as e2:
                logging.warning(f"global_indices fallback {s}: {e2}")
    return out

glob_ = global_indices

def render_global_marquee():
    try: data = glob_()
    except Exception: data = []
    if not data:
        st.markdown('<div class="gidxw"><div class="gidx"><span class="gi nt">'
                    '<span class="nm">Global indices unavailable</span></span>'
                    '</div></div>', unsafe_allow_html=True)
        return
    items = ""
    for it in data:
        pct = it["c"]
        cls = "up" if pct >= 0.3 else ("dn" if pct <= -0.3 else "nt")
        arrow = "▲" if pct >= 0 else "▼"
        items += (f'<span class="gi {cls}"><span class="flag">{it["flag"]}</span>'
                  f'<span class="nm">{it["n"]}</span>'
                  f'<span class="px">{it["l"]:,.2f}</span>'
                  f'<span class="chg">{arrow} {it["chg"]:+,.2f} ({pct:+.2f}%)</span>'
                  f'<span class="sent">{it["sent"]}</span></span>')
    st.markdown(f'<div class="gidxw"><div class="gidx">{items}{items}</div></div>',
                unsafe_allow_html=True)

# ═══ NSE / BSE UNIVERSE ═══
NSE_URL_MAIN = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_URL_SME = "https://nsearchives.nseindia.com/content/equities/SME_EQUITY_L.csv"
_SEED = ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS","HINDUNILVR.NS","ITC.NS",
         "SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS","LT.NS","AXISBANK.NS","BAJFINANCE.NS",
         "ASIANPAINT.NS","MARUTI.NS","SUNPHARMA.NS","TITAN.NS","WIPRO.NS","ULTRACEMCO.NS",
         "NESTLEIND.NS","POWERGRID.NS","NTPC.NS","HCLTECH.NS","M&M.NS","TATAMOTORS.NS",
         "ADANIENT.NS","JSWSTEEL.NS","TATASTEEL.NS","INDUSINDBK.NS","TECHM.NS","BAJAJFINSV.NS",
         "ONGC.NS","HDFCLIFE.NS","CIPLA.NS","DRREDDY.NS","DIVISLAB.NS","BRITANNIA.NS",
         "EICHERMOT.NS","APOLLOHOSP.NS","COALINDIA.NS","BPCL.NS","HEROMOTOCO.NS","GRASIM.NS",
         "SBILIFE.NS","ADANIPORTS.NS","TATACONSUM.NS","PIDILITIND.NS","DABUR.NS","HAVELLS.NS",
         "SIEMENS.NS","BEL.NS","IOC.NS","VEDL.NS","HINDALCO.NS","DLF.NS","GODREJCP.NS",
         "ICICIPRULI.NS","SHREECEM.NS","AMBUJACEM.NS","BANKBARODA.NS","PNB.NS","CANBK.NS",
         "IDFCFIRSTB.NS","FEDERALBNK.NS","AUBANK.NS","IRCTC.NS","ZOMATO.NS","PAYTM.NS","NYKAA.NS",
         "POLICYBZR.NS","PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","LTIM.NS","PAGEIND.NS",
         "VOLTAS.NS","CROMPTON.NS","POLYCAB.NS","DIXON.NS","TRENT.NS","BIOCON.NS","LUPIN.NS",
         "AUROPHARMA.NS","TORNTPHARM.NS","ALKEM.NS","INDIGO.NS","JUBLFOOD.NS","DMART.NS",
         "BERGEPAINT.NS","COLPAL.NS","MARICO.NS","UBL.NS","RADICO.NS","VBL.NS","MRF.NS",
         "APOLLOTYRE.NS","BOSCHLTD.NS","MOTHERSON.NS"]

@st.cache_data(ttl=86400, show_spinner=False)
def load_nse_full():
    rows = []; src_msg = ""
    from io import StringIO
    for url in [NSE_URL_MAIN, NSE_URL_SME]:
        try:
            r = requests.get(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36"
                    ),
                    "Accept": "text/csv,application/csv,text/plain,*/*",
                    "Accept-Language": "en-US,en;q=0.9",
                    "Referer": "https://www.nseindia.com/",
                },
                timeout=30,
            )
            r.raise_for_status()
            df = pd.read_csv(StringIO(r.text))
            df.columns = [c.strip().upper() for c in df.columns]
            for _, row in df.iterrows():
                sym = str(row.get("SYMBOL", "")).strip().upper()
                name = str(row.get("NAME OF COMPANY", "")).strip()
                series = str(row.get("SERIES", row.get(" SERIES", ""))).strip()
                isin = str(row.get("ISIN NUMBER", "")).strip()
                if not sym or sym == "NAN": continue
                if series and series not in ("EQ", "BE", "BZ"): continue
                rows.append({"Symbol": sym, "YFTicker": f"{sym}.NS",
                              "Exchange": "NSE", "Name": name, "ISIN": isin})
        except Exception as e:
            logging.warning(f"NSE download {url}: {e}")
            continue
    if not rows:
        for s in _SEED:
            base = s.replace(".NS", "")
            rows.append({"Symbol": base, "YFTicker": s, "Exchange": "NSE",
                          "Name": base, "ISIN": ""})
        src_msg = "Built-in seed (NSE download failed)"
    else:
        src_msg = f"NSE full universe ({len(rows)} symbols)"
    return pd.DataFrame(rows).drop_duplicates(subset=["YFTicker"]).reset_index(drop=True), src_msg

@st.cache_data(ttl=86400, show_spinner=False)
def load_bse_full():
    try:
        r = requests.get(
            "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json,text/plain,*/*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": "https://www.bseindia.com/",
            },
            params={"Group": "", "Scripcode": "", "industry": "",
                    "segment": "Equity", "status": "Active"},
            timeout=30,
        )
        t = (r.json().get("Table") or r.json().get("Data") or [])
        rows = [{"Symbol": str(it.get("SCRIP_CD") or "").strip(),
                  "YFTicker": f"{str(it.get('SCRIP_CD') or '').strip()}.BO",
                  "Exchange": "BSE", "Name": str(it.get("Scrip_Name") or "").strip(),
                  "ISIN": str(it.get("ISIN_NUMBER", ""))}
                 for it in t if it.get("SCRIP_CD")]
        if rows: return pd.DataFrame(rows).drop_duplicates(subset=["YFTicker"]).reset_index(drop=True)
    except Exception as e:
        logging.warning(f"BSE download: {e}")
    return pd.DataFrame(columns=["Symbol", "YFTicker", "Exchange", "Name", "ISIN"])

def uni():
    if "uni_df" not in st.session_state:
        nse_df, nse_src = load_nse_full()
        bse_df = load_bse_full()
        st.session_state.uni_df = pd.concat([nse_df, bse_df], ignore_index=True)
        st.session_state["_src"] = nse_src
    return st.session_state.uni_df

def search_uni(q, df, lim=25):
    if not q or not q.strip(): return df.head(lim).copy()
    qq = re.sub(r"\.(ns|bo|nse|bse)$", "", q.strip().lower())
    m = (df["Symbol"].str.lower().str.contains(qq, regex=False, na=False) |
         df["Name"].str.lower().str.contains(qq, regex=False, na=False) |
         df["ISIN"].str.lower().str.contains(qq, regex=False, na=False))
    o = df[m].head(lim).copy()
    if o.empty and qq.isdigit(): o = df[df["Symbol"] == qq].head(lim).copy()
    return o

# ═══ TICKER TAPE ═══
TCKS = [("RELIANCE","RELIANCE.NS"),("TCS","TCS.NS"),("HDFCBANK","HDFCBANK.NS"),("INFY","INFY.NS"),
        ("ICICIBANK","ICICIBANK.NS"),("HINDUNILVR","HINDUNILVR.NS"),("ITC","ITC.NS"),("SBIN","SBIN.NS"),
        ("BHARTIARTL","BHARTIARTL.NS"),("KOTAKBANK","KOTAKBANK.NS"),("LT","LT.NS"),
        ("AXISBANK","AXISBANK.NS"),("BAJFINANCE","BAJFINANCE.NS"),("ASIANPAINT","ASIANPAINT.NS"),
        ("MARUTI","MARUTI.NS"),("SUNPHARMA","SUNPHARMA.NS"),("TITAN","TITAN.NS"),("WIPRO","WIPRO.NS"),
        ("ADANIENT","ADANIENT.NS"),("TATAMOTORS","TATAMOTORS.NS")]

@st.cache_data(ttl=60, show_spinner=False)
def tickq():
    o = []
    try:
        d = yf.download([s for _, s in TCKS], period="5d", progress=False, auto_adjust=True,
                         group_by="ticker", threads=True)
        for n, s in TCKS:
            try:
                c = d[s]["Close"].dropna() if isinstance(d.columns, pd.MultiIndex) else d["Close"].dropna()
                if len(c) >= 2:
                    px, pv = float(c.iloc[-1]), float(c.iloc[-2])
                    o.append({"symbol": n, "price": px, "chg": (px / pv - 1) * 100 if pv else 0})
            except Exception as e:
                logging.warning(f"tickq {s}: {e}")
    except Exception as e:
        logging.warning(f"tickq download: {e}")
    return o

@st.cache_data(ttl=60, show_spinner=False)
def nifty():
    try:
        d = yf.download("^NSEI", period="5d", progress=False, auto_adjust=True)
        if d is None or d.empty: return None
        if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
        l, pv = float(d["Close"].iloc[-1]), float(d["Close"].iloc[-2])
        q = tickq()
        return {"last": l, "chg": l - pv, "pct": (l / pv - 1) * 100 if pv else 0,
                "low": float(d["Low"].iloc[-1]), "high": float(d["High"].iloc[-1]),
                "adv": sum(1 for x in q if x["chg"] > 0),
                "dec": sum(1 for x in q if x["chg"] < 0)}
    except Exception as e:
        logging.warning(f"nifty: {e}")
        return None

# ═══ BENCHMARK ═══
@st.cache_data(ttl=1800, show_spinner=False)
def get_benchmark_data(period="2y"):
    try:
        d = yf.download("^NSEI", period=period, interval="1d",
                        progress=False, auto_adjust=True)
        if d is None or d.empty: return None
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.dropna(subset=["Close"])
        return d if not d.empty else None
    except Exception as e:
        logging.warning(f"get_benchmark_data: {e}")
        return None

# ═══ ALPHA / BETA ═══
# Alpha definition (Jensen):
#   stock_annual  = geometric annualised return of the stock over the window
#   bench_annual  = geometric annualised return of Nifty 50 (^NSEI)
#   beta          = Cov(r_s, r_b) / Var(r_b)  (capped to [-3, 5])
#   alpha_annual  = stock_annual − (rf + beta · (bench_annual − rf))
#                   expressed in percent. Requires ≥120 overlapping daily
#                   observations (~6 months); otherwise returns None.
# R² is corr(r_s, r_b)² — used as a noise gate in Filter 2 (min 0.4).
def compute_alpha_beta(stock_df, bench_df=None, rf_annual=0.06):
    try:
        if stock_df is None or stock_df.empty: return None
        if bench_df is None: bench_df = get_benchmark_data()
        if bench_df is None or bench_df.empty: return None
        stock_ret = stock_df["Close"].pct_change().dropna()
        bench_ret = bench_df["Close"].pct_change().dropna()
        common = stock_ret.index.intersection(bench_ret.index)
        # Require at least ~6 months of overlapping daily data for reliable
        # annualisation. Below this the alpha/beta numbers are noise.
        MIN_OBS = 120
        if len(common) < MIN_OBS: return None
        sr = stock_ret.loc[common].tail(252)
        br = bench_ret.loc[common].tail(252)
        if len(sr) < MIN_OBS or len(br) < MIN_OBS: return None
        try:
            cov_matrix = np.cov(sr.values, br.values, ddof=0)
            cov = float(cov_matrix[0][1])
        except Exception: cov = 0.0
        var_b = float(br.var())
        beta = cov / var_b if var_b and var_b > 0 else 1.0
        beta = max(-3.0, min(5.0, beta))
        stock_annual = ((1 + sr).prod() ** (252 / len(sr)) - 1) * 100
        bench_annual = ((1 + br).prod() ** (252 / len(br)) - 1) * 100
        rf_pct = rf_annual * 100
        alpha_annual = stock_annual - (rf_pct + beta * (bench_annual - rf_pct))
        try:
            corr = float(sr.corr(br))
            r_squared = corr ** 2 if not pd.isna(corr) else 0.0
        except Exception: corr, r_squared = 0.0, 0.0
        stock_vol = float(sr.std() * np.sqrt(252) * 100)
        bench_vol = float(br.std() * np.sqrt(252) * 100)
        excess_ret = stock_annual - rf_pct
        sharpe = excess_ret / stock_vol if stock_vol > 0 else 0.0
        neg_ret = sr[sr < 0]
        downside = float(neg_ret.std() * np.sqrt(252) * 100) if len(neg_ret) > 5 else stock_vol
        sortino = excess_ret / downside if downside > 0 else 0.0
        diff = sr - br
        tracking_error = float(diff.std() * np.sqrt(252) * 100)
        info_ratio = (stock_annual - bench_annual) / tracking_error if tracking_error > 0 else 0.0
        try:
            closes_used = stock_df["Close"].loc[common].tail(252)
            if len(closes_used) > 0:
                cummax = closes_used.cummax()
                # Guard zero / near-zero cummax to avoid div-by-zero or Inf
                safe_cm = cummax.replace(0, np.nan)
                dd_series = (closes_used - cummax) / safe_cm
                max_dd = float(dd_series.min() * 100) if dd_series.notna().any() else 0.0
            else:
                max_dd = 0.0
        except Exception:
            max_dd = 0.0
        # Capture ratios — return None when insufficient (no fake 100)
        up_capture = down_capture = None
        try:
            up_mask = br > 0; down_mask = br < 0
            if up_mask.sum() > 5 and br[up_mask].mean() != 0:
                up_capture = round(float(sr[up_mask].mean() / br[up_mask].mean() * 100), 1)
            if down_mask.sum() > 5 and br[down_mask].mean() != 0:
                down_capture = round(float(sr[down_mask].mean() / br[down_mask].mean() * 100), 1)
        except Exception:
            pass
        if alpha_annual > 10 and sharpe > 1.0: verdict = "Excellent"
        elif alpha_annual > 5 and sharpe > 0.5: verdict = "Good"
        elif alpha_annual > 0: verdict = "Positive"
        elif alpha_annual > -5: verdict = "Neutral"
        else: verdict = "Underperforming"
        if beta > 1.3: beta_lbl = "Aggressive"
        elif beta > 0.8: beta_lbl = "Market-like"
        elif beta > 0.3: beta_lbl = "Defensive"
        else: beta_lbl = "Market-neutral"
        return {"alpha": round(alpha_annual, 2), "beta": round(beta, 2),
                "sharpe": round(sharpe, 2), "sortino": round(sortino, 2),
                "info_ratio": round(info_ratio, 2), "r_squared": round(r_squared, 2),
                "tracking_error": round(tracking_error, 2),
                "stock_vol": round(stock_vol, 2), "bench_vol": round(bench_vol, 2),
                "stock_annual": round(stock_annual, 2), "bench_annual": round(bench_annual, 2),
                "max_dd": round(max_dd, 2), "up_capture": up_capture,
                "down_capture": down_capture, "verdict": verdict,
                "beta_label": beta_lbl,
                "corr": round(corr, 2) if not pd.isna(corr) else 0.0, "n_obs": len(sr)}
    except Exception as e:
        logging.warning(f"compute_alpha_beta: {e}")
        return None

# ═══ INDICATORS ═══
def rsi(s, p=14):
    d = s.diff(); g = d.where(d > 0, 0).rolling(p).mean()
    l = (-d.where(d < 0, 0)).rolling(p).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))

def supertrend(df, p=10, m=3.0):
    """
    Vectorized Supertrend (NumPy).

    Classic Supertrend is path-dependent, so one sequential pass remains.
    Everything else (True Range, ATR, basic bands) is fully vectorized.
    ~10-30× faster than the original pandas .iloc loop on typical series.
    """
    n = len(df)
    if n <= p:
        return (pd.Series(np.nan, index=df.index),
                pd.Series(0, index=df.index, dtype=int))

    high = df["High"].to_numpy(dtype=np.float64, copy=False)
    low = df["Low"].to_numpy(dtype=np.float64, copy=False)
    close = df["Close"].to_numpy(dtype=np.float64, copy=False)

    # ── True Range (fully vectorized) ──
    prev_close = np.empty(n, dtype=np.float64)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_close),
                               np.abs(low - prev_close)))

    # ── ATR as SMA of TR (vectorized via cumsum) ──
    # cumsum trick: SMA[i] = (cumsum[i] - cumsum[i-p]) / p
    csum = np.cumsum(tr)
    atr = np.full(n, np.nan, dtype=np.float64)
    atr[p - 1:] = (csum[p - 1:] - np.concatenate(([0.0], csum[:-p]))) / p

    # ── Basic upper / lower bands ──
    hl2 = (high + low) * 0.5
    basic_upper = hl2 + m * atr
    basic_lower = hl2 - m * atr

    # ── Final Supertrend + direction (one sequential pass) ──
    st = np.full(n, np.nan, dtype=np.float64)
    direction = np.ones(n, dtype=np.int8)

    # First valid bar
    st[p] = basic_upper[p]
    direction[p] = 1

    for i in range(p + 1, n):
        prev_st = st[i - 1]
        prev_dir = direction[i - 1]
        c = close[i]

        if c > prev_st:
            direction[i] = 1
        elif c < prev_st:
            direction[i] = -1
        else:
            direction[i] = prev_dir

        if direction[i] == 1:
            # Long: trail with lower band, never decrease while staying long
            if prev_dir == 1:
                st[i] = basic_lower[i] if basic_lower[i] > prev_st else prev_st
            else:
                st[i] = basic_lower[i]
        else:
            # Short: trail with upper band, never increase while staying short
            if prev_dir == -1:
                st[i] = basic_upper[i] if basic_upper[i] < prev_st else prev_st
            else:
                st[i] = basic_upper[i]

    return (pd.Series(st, index=df.index),
            pd.Series(direction, index=df.index, dtype=int))

def super_ai(df):
    c = df["Close"]; sl, _ = supertrend(df); e20 = c.ewm(span=20, adjust=False).mean()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(),
                     (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean(); mu, ml = e20 + 1.5 * a, e20 - 1.5 * a
    md = pd.Series(index=df.index, dtype=int); md[c > mu] = 1; md[c < ml] = -1
    md = md.ffill().fillna(1)
    m2 = np.where(md == 1, ml, mu)
    s = (sl + pd.Series(m2, index=df.index)) / 2
    sd = np.where((sl.notna()) & (pd.Series(m2, index=df.index).notna()), np.sign(s - c), 0)
    return s, sd

def hma(series, period=20):
    """Hull MA — vectorized via np.convolve; safe fallback for NaN input."""
    n = int(period); half = max(1, n // 2); sq = max(1, int(np.sqrt(n)))
    arr = np.asarray(series.values, dtype=float); L = len(arr)
    out = np.full(L, np.nan)
    if L < n + sq - 1:
        return pd.Series(out, index=series.index)
    if np.isnan(arr).any():
        s = series.astype(float)
        hw = np.arange(1, half + 1) / np.arange(1, half + 1).sum()
        fw = np.arange(1, n + 1) / np.arange(1, n + 1).sum()
        w1 = s.rolling(half).apply(lambda x: np.dot(x, hw), raw=True)
        w2 = s.rolling(n).apply(lambda x: np.dot(x, fw), raw=True)
        d = 2 * w1 - w2
        sqw = np.arange(1, sq + 1) / np.arange(1, sq + 1).sum()
        return d.rolling(sq).apply(lambda x: np.dot(x, sqw), raw=True)
    hw = np.arange(1, half + 1, dtype=float)
    fw = np.arange(1, n + 1, dtype=float)
    w1 = np.convolve(arr, hw[::-1], mode='valid') / hw.sum()
    w2 = np.convolve(arr, fw[::-1], mode='valid') / fw.sum()
    d = 2 * w1[n - half:] - w2
    if len(d) < sq:
        return pd.Series(out, index=series.index)
    sqw = np.arange(1, sq + 1, dtype=float)
    final_valid = np.convolve(d, sqw[::-1], mode='valid') / sqw.sum()
    out[n + sq - 2:] = final_valid
    return pd.Series(out, index=series.index)

def keltner(df, period=20, mult=2.0):
    c = df["Close"]; ema = c.ewm(span=period, adjust=False).mean()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(),
                     (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return ema + mult * atr, ema, ema - mult * atr

def vwap_calc(df, window=20):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    return (tp * df["Volume"]).rolling(window).sum() / df["Volume"].rolling(window).sum().replace(0, np.nan)

def cmf(df, period=20):
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]).replace(0, np.nan)
    return (mfm * df["Volume"]).rolling(period).sum() / df["Volume"].rolling(period).sum().replace(0, np.nan)

def tsi_calc(series, long=25, short=13):
    m = series.diff()
    e1 = m.ewm(span=long, adjust=False).mean(); e2 = e1.ewm(span=short, adjust=False).mean()
    a1 = m.abs().ewm(span=long, adjust=False).mean(); a2 = a1.ewm(span=short, adjust=False).mean()
    return 100 * e2 / a2.replace(0, np.nan)

def kst(series):
    r10 = series.pct_change(10) * 100; r15 = series.pct_change(15) * 100
    r20 = series.pct_change(20) * 100; r30 = series.pct_change(30) * 100
    return (r10.rolling(10).mean() * 1 + r15.rolling(10).mean() * 2 +
            r20.rolling(10).mean() * 3 + r30.rolling(15).mean() * 4)

def force_idx(df, period=13):
    return (df["Close"].diff() * df["Volume"]).ewm(span=period, adjust=False).mean()

def stoch_rsi(series, period=14, k=3, d=3):
    r = rsi(series, period)
    lo = r.rolling(period).min(); hi = r.rolling(period).max()
    sr = 100 * (r - lo) / (hi - lo).replace(0, np.nan)
    return sr.rolling(k).mean(), sr.rolling(k).mean().rolling(d).mean()

def zsc(series, period=20):
    m = series.rolling(period).mean(); s = series.rolling(period).std()
    return (series - m) / s.replace(0, np.nan)

def chandelier_exit(df, period=22, mult=3.0):
    """
    Fast Chandelier Exit (vectorized NumPy + minimal pandas).

    Semantic note (v6.2+):
      - direction  1 = long, -1 = short
      - while long:  stop = max(prior stop, highest-high − mult·ATR)  (never loosens)
      - while short: stop = min(prior stop, lowest-low  + mult·ATR)  (never loosens)
      - flip occurs when close crosses the prior-bar stop
    Anyone with cached CE_Dir / CE_Stop expectations from pre-v6.2 should re-run.

    Returns (stop_series, direction_series).
    """
    n = len(df)
    if n < period + 2:
        return (pd.Series(np.nan, index=df.index),
                pd.Series(1, index=df.index, dtype=int))

    high = df["High"].to_numpy(dtype=float, copy=False)
    low = df["Low"].to_numpy(dtype=float, copy=False)
    close = df["Close"].to_numpy(dtype=float, copy=False)

    # True Range
    prev_c = np.empty(n)
    prev_c[0] = close[0]
    prev_c[1:] = close[:-1]
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))

    # ATR (SMA)
    atr = np.full(n, np.nan)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = atr[i - 1] + (tr[i] - tr[i - period]) / period

    # Rolling highest high / lowest low (simple loop is fine & clear for period~22)
    hh = np.full(n, np.nan)
    ll = np.full(n, np.nan)
    for i in range(period - 1, n):
        hh[i] = np.max(high[i - period + 1:i + 1])
        ll[i] = np.min(low[i - period + 1:i + 1])

    long_raw = hh - mult * atr
    short_raw = ll + mult * atr

    # Direction: long when close > previous long_raw
    direction = np.ones(n, dtype=np.int8)
    for i in range(period, n):
        if close[i] > long_raw[i - 1]:
            direction[i] = 1
        elif close[i] < short_raw[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    # Trailing stop
    ce = np.full(n, np.nan)
    for i in range(period, n):
        if direction[i] == 1:
            raw = long_raw[i]
            # never decrease the long stop while staying long
            if i > period and direction[i - 1] == 1 and not np.isnan(ce[i - 1]):
                ce[i] = max(raw, ce[i - 1])
            else:
                ce[i] = raw
        else:
            raw = short_raw[i]
            if i > period and direction[i - 1] == -1 and not np.isnan(ce[i - 1]):
                ce[i] = min(raw, ce[i - 1])
            else:
                ce[i] = raw

    return (pd.Series(ce, index=df.index),
            pd.Series(direction, index=df.index, dtype=int))

def fib_levels(df, lookback=120):
    recent = df.tail(lookback)
    sh = float(recent["High"].max()); sl = float(recent["Low"].min()); diff = sh - sl
    return {"0.0%": sh, "23.6%": sh - 0.236 * diff, "38.2%": sh - 0.382 * diff,
            "50.0%": sh - 0.500 * diff, "61.8%": sh - 0.618 * diff,
            "78.6%": sh - 0.786 * diff, "100.0%": sl}, sh, sl

def fib_position(df, lookback=120):
    lv, sh, sl = fib_levels(df, lookback)
    c = float(df["Close"].iloc[-1]); diff = sh - sl or 1.0; pos = (sh - c) / diff
    if pos <= 0.236: return "Above 23.6%", 10.0
    if pos <= 0.382: return "23.6–38.2%", 8.5
    if pos <= 0.500: return "38.2–50%", 7.0
    if pos <= 0.618: return "50–61.8%", 5.5
    if pos <= 0.786: return "61.8–78.6%", 3.5
    return "Below 78.6%", 2.0

def add_ind(df):
    df = df.copy(); c = df["Close"]
    df["RSI2"] = rsi(c, 2); df["RSI14"] = rsi(c, 14)
    df["SMA20"] = c.rolling(20).mean(); df["SMA50"] = c.rolling(50).mean()
    df["SMA200"] = c.rolling(200).mean()
    df["EMA12"] = c.ewm(span=12, adjust=False).mean()
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(),
                     (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean(); df["ATR_pct"] = df["ATR"] / c.replace(0, np.nan) * 100
    df["VolSMA20"] = df["Volume"].rolling(20).mean()
    df["VolRatio"] = df["Volume"] / df["VolSMA20"].replace(0, np.nan)
    df["BB_Mid"] = c.rolling(20).mean(); sd = c.rolling(20).std()
    df["BB_Upper"] = df["BB_Mid"] + 2 * sd; df["BB_Lower"] = df["BB_Mid"] - 2 * sd
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"].replace(0, np.nan) * 100
    df["BB_PctB"] = (c - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
    e12 = c.ewm(span=12, adjust=False).mean(); e26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = e12 - e26
    df["MACD_Sig"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Sig"]
    df["DonchHigh"] = df["High"].rolling(20).max(); df["DonchLow"] = df["Low"].rolling(20).min()
    sl, d = supertrend(df); df["Supertrend"] = sl; df["ST_Dir"] = d
    sa, sd_ = super_ai(df); df["SuperAI"] = sa; df["SuperAI_Dir"] = sd_
    h, l = df["High"], df["Low"]
    tk = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kj = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["Tenkan"] = tk; df["Kijun"] = kj
    df["SenkouA"] = ((tk + kj) / 2).shift(26)
    df["SenkouB"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    lo14, hi14 = df["Low"].rolling(14).min(), df["High"].rolling(14).max()
    rng = (hi14 - lo14).replace(0, np.nan)
    df["StochK"] = 100 * (c - lo14) / rng; df["StochD"] = df["StochK"].rolling(3).mean()
    pdm = df["High"].diff(); mdm = -df["Low"].diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0.0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0.0)
    a14 = tr.rolling(14).mean()
    pdi = 100 * (pdm.rolling(14).mean() / a14.replace(0, np.nan))
    mdi = 100 * (mdm.rolling(14).mean() / a14.replace(0, np.nan))
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["ADX"] = dx.rolling(14).mean(); df["PlusDI"] = pdi; df["MinusDI"] = mdi
    tp = (df["High"] + df["Low"] + c) / 3
    df["CCI"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std().replace(0, np.nan))
    df["OBV"] = (np.sign(c.diff()).fillna(0) * df["Volume"]).cumsum()
    df["WilliamsR"] = -100 * (hi14 - c) / rng; df["ROC"] = c.pct_change(12) * 100
    df["Body"] = (df["Close"] - df["Open"]).abs(); df["Range"] = df["High"] - df["Low"]
    df["UpperShadow"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    df["LowerShadow"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
    df["IsGreen"] = df["Close"] > df["Open"]
    df["HMA20"] = hma(c, 20); df["HMA50"] = hma(c, 50)
    ku, km, kl = keltner(df, 20, 2.0)
    df["KC_Upper"] = ku; df["KC_Mid"] = km; df["KC_Lower"] = kl
    df["VWAP20"] = vwap_calc(df, 20); df["CMF"] = cmf(df, 20)
    df["TSI"] = tsi_calc(c); df["KST"] = kst(c); df["ForceIdx"] = force_idx(df)
    sk, sd2 = stoch_rsi(c, 14, 3, 3)
    df["StochRSI_K"] = sk; df["StochRSI_D"] = sd2
    df["ZScore"] = zsc(c, 20)
    df["PrevDayHigh"] = df["High"].shift(1); df["PrevDayLow"] = df["Low"].shift(1)
    df["High52W"] = df["High"].rolling(252).max(); df["Low52W"] = df["Low"].rolling(252).min()
    df["Return1D"] = c.pct_change(1); df["Return5D"] = c.pct_change(5)
    df["Return1M"] = c.pct_change(21); df["Return3M"] = c.pct_change(63)
    df["Return6M"] = c.pct_change(126); df["Return1Y"] = c.pct_change(252)
    df["Vol20"] = df["Return1D"].rolling(20).std() * np.sqrt(252) * 100
    df["Vol60"] = df["Return1D"].rolling(60).std() * np.sqrt(252) * 100
    return df

def add_master(df):
    df = df.copy(); c, h, l = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    vp = (h - l.shift()).abs(); vm = (l - h.shift()).abs()
    df["VI_Plus"] = vp.rolling(14).sum() / tr.rolling(14).sum().replace(0, np.nan)
    df["VI_Minus"] = vm.rolling(14).sum() / tr.rolling(14).sum().replace(0, np.nan)
    # Fast Parabolic SAR (NumPy arrays)
    n = len(df)
    psar = np.full(n, np.nan)
    if n > 1:
        high_a = h.to_numpy(dtype=float, copy=False)
        low_a = l.to_numpy(dtype=float, copy=False)
        af, af_max = 0.02, 0.2
        ep = high_a[0]
        sar = low_a[0]
        trend = 1          # 1 = long, -1 = short
        psar[0] = sar
        for i in range(1, n):
            sar = sar + af * (ep - sar)
            if trend == 1:
                if low_a[i] < sar:
                    trend = -1
                    sar = ep
                    ep = low_a[i]
                    af = 0.02
                else:
                    if high_a[i] > ep:
                        ep = high_a[i]
                        af = min(af + 0.02, af_max)
            else:
                if high_a[i] > sar:
                    trend = 1
                    sar = ep
                    ep = high_a[i]
                    af = 0.02
                else:
                    if low_a[i] < ep:
                        ep = low_a[i]
                        af = min(af + 0.02, af_max)
            psar[i] = sar
    df["PSAR"] = pd.Series(psar, index=df.index)
    tp = (h + l + c) / 3; mf = tp * df["Volume"]
    pmf = mf.where(tp > tp.shift(), 0.0).rolling(14).sum()
    nmf = mf.where(tp < tp.shift(), 0.0).rolling(14).sum()
    df["MFI"] = 100 - 100 / (1 + pmf / nmf.replace(0, np.nan))
    hl2 = (h + l) / 2; hh, ll = hl2.rolling(9).max(), hl2.rolling(9).min()
    x = 2 * ((hl2 - ll) / (hh - ll).replace(0, np.nan) - 0.5)
    x = (0.33 * x + 0.67 * x.shift(1).fillna(0)).clip(-0.999, 0.999)
    df["Fisher"] = 0.5 * np.log((1 + x) / (1 - x))
    e1 = c.ewm(span=20, adjust=False).mean(); e2 = e1.ewm(span=20, adjust=False).mean()
    df["ZLEMA"] = 2 * e1 - e2
    try:
        ce, cdir = chandelier_exit(df, 22, 3.0)
        df["CE_Stop"] = ce; df["CE_Dir"] = cdir
    except Exception as e:
        logging.warning(f"chandelier_exit: {e}")
        df["CE_Stop"] = np.nan; df["CE_Dir"] = 1
    try:
        lv, _, _ = fib_levels(df, 120)
        for k, v in lv.items(): df[f"Fib_{k}"] = v
    except Exception as e:
        logging.warning(f"fib_levels: {e}")
    return df

# (Old sc_master removed — the real-value version later in the file is the active one)

# ── Candlestick helpers ──
def marubozu(df, i=-1):
    try:
        r = df.iloc[i]
        if not r["IsGreen"]: return False
        rg = float(r["Range"])
        return (rg > 0 and float(r["Body"]) / rg >= 0.85 and
                float(r["UpperShadow"]) / rg <= 0.08 and float(r["LowerShadow"]) / rg <= 0.08)
    except Exception: return False

def hammer(df, i=-1):
    try:
        r = df.iloc[i]; rg = float(r["Range"])
        if rg <= 0: return False
        b = float(r["Body"])
        if b / rg > 0.35 or float(r["LowerShadow"]) < 2 * b or float(r["UpperShadow"]) > b * 0.6: return False
        s20 = df["SMA20"].iloc[i] if "SMA20" in df.columns else None
        if s20 is not None and pd.notna(s20) and float(r["Close"]) > float(s20): return False
        return True
    except Exception: return False

def engulfing(df, i=-1):
    """Bullish engulfing. Requires at least 2 bars."""
    try:
        if len(df) < 2:
            return False
        idx = i if i >= 0 else len(df) + i
        if idx < 1 or idx >= len(df):
            return False
        cr, pv = df.iloc[idx], df.iloc[idx - 1]
        if not cr["IsGreen"] or pv["IsGreen"]:
            return False
        return (float(cr["Close"]) > float(pv["Open"]) and
                float(cr["Open"]) < float(pv["Close"]) and
                float(cr["Body"]) >= float(pv["Body"]) * 1.1)
    except Exception:
        return False

def doji(df, i=-1):
    try:
        r = df.iloc[i]; rg = float(r["Range"])
        return rg > 0 and float(r["Body"]) / rg <= 0.10
    except Exception: return False

def morning_star(df, i=-1):
    """3-bar Morning Star. Requires at least 3 bars."""
    try:
        if len(df) < 3:
            return False
        # Resolve negative index safely
        idx = i if i >= 0 else len(df) + i
        if idx < 2 or idx >= len(df):
            return False
        c1, c2, c3 = df.iloc[idx - 2], df.iloc[idx - 1], df.iloc[idx]
        return (not c1["IsGreen"] and float(c2["Body"]) < float(c1["Body"]) * 0.5 and
                c3["IsGreen"] and
                float(c3["Close"]) > (float(c1["Open"]) + float(c1["Close"])) / 2)
    except Exception:
        return False

def three_white_soldiers(df, i=-1):
    """3 consecutive green bars with rising closes. Requires at least 3 bars."""
    try:
        if len(df) < 3:
            return False
        idx = i if i >= 0 else len(df) + i
        if idx < 2 or idx >= len(df):
            return False
        c1, c2, c3 = df.iloc[idx - 2], df.iloc[idx - 1], df.iloc[idx]
        return (c1["IsGreen"] and c2["IsGreen"] and c3["IsGreen"] and
                float(c1["Close"]) < float(c2["Close"]) < float(c3["Close"]))
    except Exception:
        return False

def bullish_harami(df, i=-1):
    """2-bar Bullish Harami. Requires at least 2 bars."""
    try:
        if len(df) < 2:
            return False
        idx = i if i >= 0 else len(df) + i
        if idx < 1 or idx >= len(df):
            return False
        c1, c2 = df.iloc[idx - 1], df.iloc[idx]
        return (not c1["IsGreen"] and c2["IsGreen"] and
                float(c2["Open"]) > float(c1["Close"]) and
                float(c2["Close"]) < float(c1["Open"]))
    except Exception:
        return False

# ═══ MOMENTUM SCORE (canonical composite used by scanner & overview) ═══
# mscore     = 14-indicator momentum composite → Stage-1, Signal Score, etc.
# sc_master  = detailed Master-Chart breakdown (different weights / more indicators).
# Both now share the same philosophy: exclude n/a, shrink toward 5.0 on low coverage.
def _cl(x, lo=0.0, hi=1.0):
    """Clamp x into [lo, hi]. NaN / None / non-numeric → midpoint (neutral).
    NOTE: plain max/min with float('nan') can return hi in CPython because
    NaN comparisons are False — that mapped missing data to 'max bullish'.
    Explicit isnan check prevents that class of latent bugs."""
    try:
        v = float(x)
        if v != v:  # NaN (faster than math.isnan / pd.isna for hot path)
            return (lo + hi) * 0.5
        return max(lo, min(hi, v))
    except Exception:
        return (lo + hi) * 0.5

# NOTE: sum(_W) = 0.96 — mscore now normalizes by actual sum
_W = {"Supertrend": 0.12, "SMA_Align": 0.08, "ADX": 0.08, "MACD": 0.08, "RSI": 0.08,
      "Stoch": 0.06, "CCI": 0.06, "WilliamsR": 0.05, "ROC": 0.05, "OBV": 0.07,
      "Volume": 0.07, "MFI": 0.06, "BB_PctB": 0.05, "Price_vs_High": 0.05}

def _is_na_sig(reason):
    """True if a strategy 'signal' is actually a missing-data placeholder."""
    if reason is None: return True
    r = str(reason).strip().lower()
    if r in ("", "n/a", "na", "error"): return True
    if "n/a" in r or "err" in r: return True
    if "need 200" in r: return True
    return False

def _raw(df):
    """
    Return 0..1 scores ONLY for indicators with real non-NaN values.
    Missing indicators are omitted (not defaulted to 0.5) so mscore can
    normalize by available weight and shrink by coverage.
    """
    l = df.iloc[-1]
    c = float(l["Close"]) if pd.notna(l.get("Close")) else None
    s = {}
    def put(k, v):
        if v is not None and not (isinstance(v, float) and pd.isna(v)):
            s[k] = _cl(v)

    if pd.notna(l.get("ST_Dir")):
        put("Supertrend", 1.0 if int(l["ST_Dir"]) == 1 else 0.0)

    parts = []
    if pd.notna(l.get("SMA20")) and pd.notna(l.get("SMA50")):
        parts.append(1.0 if l["SMA20"] > l["SMA50"] else 0.0)
    if pd.notna(l.get("SMA50")) and pd.notna(l.get("SMA200")):
        parts.append(1.0 if l["SMA50"] > l["SMA200"] else 0.0)
    if parts:
        put("SMA_Align", sum(parts) / len(parts))

    if pd.notna(l.get("ADX")): put("ADX", (float(l["ADX"]) - 15) / 25)
    if pd.notna(l.get("MACD_Hist")) and c: put("MACD", 0.5 + float(l["MACD_Hist"]) / (c * 0.05))
    if pd.notna(l.get("RSI14")): put("RSI", (float(l["RSI14"]) - 30) / 40)
    if pd.notna(l.get("StochK")): put("Stoch", (float(l["StochK"]) - 20) / 60)
    if pd.notna(l.get("CCI")): put("CCI", (float(l["CCI"]) + 100) / 200)
    if pd.notna(l.get("WilliamsR")): put("WilliamsR", (float(l["WilliamsR"]) + 100) / 100)
    if pd.notna(l.get("ROC")): put("ROC", (float(l["ROC"]) + 5) / 15)
    try:
        obv_diff = df["OBV"].tail(10).diff().mean()
        if pd.notna(obv_diff) and c: put("OBV", 0.5 + float(obv_diff) / (c * 1000))
    except Exception: pass
    if pd.notna(l.get("VolRatio")): put("Volume", (float(l["VolRatio"]) - 0.5) / 1.5)
    if pd.notna(l.get("MFI")): put("MFI", float(l["MFI"]) / 100.0)
    if pd.notna(l.get("BB_PctB")): put("BB_PctB", float(l["BB_PctB"]))
    try:
        h20 = float(df["High"].tail(20).max())
        if c and h20 > 0: put("Price_vs_High", c / h20)
    except Exception: pass
    return s

def mscore(df):
    s = _raw(df)
    wsum = sum(_W[k] for k in s if k in _W)
    wmax = sum(_W.values())  # 0.96 — normalised below
    if wsum <= 0:
        return 5.0, "No Data", s
    raw_sc = sum(_W[k] * s[k] for k in s if k in _W) / wsum * 10.0
    coverage = wsum / wmax if wmax > 0 else 0.0
    # shrink toward neutral when data coverage is low (short slices)
    conf = min(1.0, coverage / 0.75)
    sc = round(5.0 + (raw_sc - 5.0) * conf, 3)
    if coverage < 0.35:
        return sc, "Insufficient", s
    if sc >= 8.0: lb = "Strong Bullish"
    elif sc >= 6.5: lb = "Bullish"
    elif sc >= 4.5: lb = "Neutral"
    elif sc >= 3.0: lb = "Bearish"
    else: lb = "Strong Bearish"
    return sc, lb, s

def st_flip_backtest(df, lb=200):
    try:
        _, d = supertrend(df); trades = []; e = None
        for i in range(1, min(len(df) - 1, lb)):
            if d.iloc[i] == 1 and d.iloc[i - 1] == -1: e = float(df["Close"].iloc[i])
            elif d.iloc[i] == -1 and d.iloc[i - 1] == 1 and e:
                xp = float(df["Close"].iloc[i]); trades.append((xp / e - 1) * 100); e = None
        if not trades:
            return {"winrate": 0, "trades": 0, "wins": 0, "losses": 0, "avg_pnl": 0, "total_pnl": 0}
        w = sum(1 for t in trades if t > 0)
        return {"winrate": w / len(trades) * 100, "trades": len(trades), "wins": w,
                "losses": len(trades) - w, "avg_pnl": float(np.mean(trades)),
                "total_pnl": float(sum(trades))}
    except Exception as e:
        logging.warning(f"st_flip_backtest: {e}")
        return {"winrate": 0, "trades": 0, "wins": 0, "losses": 0, "avg_pnl": 0, "total_pnl": 0}

mls = st_flip_backtest

def _py(p): return p if p in ("6mo", "1y", "2y", "5y", "max") else "1y"

@st.cache_data(ttl=300, show_spinner=False)
def load_yf(tkr, period="1y", interval="1d"):
    try:
        t = tkr.strip().upper(); hs = any(t.endswith(s) for s in [".NS", ".BO", ".NSE", ".BSE"])
        if not hs and t.replace("&", "").replace("-", "").replace(".", "").isalnum():
            for sfx in (".NS", ".BO"):
                d = yf.download(t + sfx, period=period, interval=interval, progress=False, auto_adjust=True)
                if d is not None and not d.empty: t = t + sfx; break
            else:
                d = yf.download(tkr, period=period, interval=interval, progress=False, auto_adjust=True)
        else:
            d = yf.download(t, period=period, interval=interval, progress=False, auto_adjust=True)
        if d is None or d.empty: return None, t
        if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
        return d.dropna(subset=["Close"]), t
    except Exception as e:
        logging.warning(f"load_yf {tkr}: {e}")
        return None, tkr

@st.cache_data(ttl=180, show_spinner=False)
def load_tf(tkr, period, interval, days=None):
    try:
        t = tkr.strip().upper(); hs = any(t.endswith(s) for s in [".NS", ".BO", ".NSE", ".BSE"])
        sym = t if hs else (t + ".NS")
        d = yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=True)
        if (d is None or d.empty) and not hs:
            d = yf.download(t + ".BO", period=period, interval=interval, progress=False, auto_adjust=True)
            if d is not None and not d.empty: sym = t + ".BO"
        if d is None or d.empty: return None, sym
        if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
        d = d.dropna(subset=["Close"])
        if days and len(d) > 0: d = d[d.index >= d.index.max() - pd.Timedelta(days=days)]
        return d, sym
    except Exception as e:
        logging.warning(f"load_tf {tkr}: {e}")
        return None, tkr

def load_tfd(tkr, tfk):
    tf = next((c for n, c in TF if n == tfk), None)
    if tf is None: return load_yf(tkr, "1y")
    return load_tf(tkr, tf["p"], tf["i"], tf.get("d"))

# end of part 1
# ═══ TREND (14) ═══
def T1(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if l["SMA20"] > l["SMA50"] and p["SMA20"] <= p["SMA50"]: return "BUY", "SMA 20/50 cross ↑"
    if l["SMA20"] < l["SMA50"] and p["SMA20"] >= p["SMA50"]: return "SELL", "SMA 20/50 cross ↓"
    return ("HOLD", "Uptrend") if l["SMA20"] > l["SMA50"] else ("HOLD", "Downtrend")

def T2(df):
    l = df.iloc[-1]
    if pd.isna(l["SMA200"]): return "HOLD", "Need 200 SMA"
    if l["SMA50"] > l["SMA200"] and l["Close"] > l["SMA200"]: return "BUY", "Golden regime"
    if l["SMA50"] < l["SMA200"] and l["Close"] < l["SMA200"]: return "SELL", "Death regime"
    return "HOLD", "Mixed"

def T3(df):
    e9 = df["Close"].ewm(span=9, adjust=False).mean()
    e21 = df["Close"].ewm(span=21, adjust=False).mean()
    if e9.iloc[-1] > e21.iloc[-1] and e9.iloc[-2] <= e21.iloc[-2]: return "BUY", "EMA 9/21 ↑"
    if e9.iloc[-1] < e21.iloc[-1] and e9.iloc[-2] >= e21.iloc[-2]: return "SELL", "EMA 9/21 ↓"
    return "HOLD", "No cross"

def T4(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if l["EMA20"] > l["EMA50"] and p["EMA20"] <= p["EMA50"]: return "BUY", "EMA 20/50 ↑"
    if l["EMA20"] < l["EMA50"] and p["EMA20"] >= p["EMA50"]: return "SELL", "EMA 20/50 ↓"
    return ("HOLD", "Uptrend") if l["EMA20"] > l["EMA50"] else ("HOLD", "Downtrend")

def T5(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["HMA20"]) or pd.isna(l["HMA50"]): return "HOLD", "n/a"
    if l["HMA20"] > l["HMA50"] and p["HMA20"] <= p["HMA50"]: return "BUY", "Hull cross ↑"
    if l["HMA20"] < l["HMA50"] and p["HMA20"] >= p["HMA50"]: return "SELL", "Hull cross ↓"
    return ("HOLD", "HMA up") if l["HMA20"] > l["HMA50"] else ("HOLD", "HMA down")

def T6(df):
    l = df.iloc[-1]
    if pd.isna(l["ST_Dir"]) or int(l["ST_Dir"]) == 0: return "HOLD", "n/a"
    if l["ST_Dir"] == 1 and l["Close"] > l["Supertrend"]: return "BUY", "Above ST"
    if l["ST_Dir"] == -1: return "SELL", "Below ST"
    return "HOLD", "Neutral"

def T7(df):
    l = df.iloc[-1]
    if pd.isna(l["SuperAI"]): return "HOLD", "n/a"
    if l["Close"] > l["SuperAI"]: return "BUY", "SuperAI bull"
    if l["Close"] < l["SuperAI"]: return "SELL", "SuperAI bear"
    return "HOLD", "Neutral"

def T8(df):
    l = df.iloc[-1]
    if pd.isna(l.get("PSAR")): return "HOLD", "n/a"
    if l["Close"] > l["PSAR"]: return "BUY", "Price > PSAR"
    return "SELL", "Price < PSAR"

def T9(df):
    l = df.iloc[-1]
    if pd.isna(l["ADX"]): return "HOLD", "n/a"
    if l["ADX"] > 25 and l["PlusDI"] > l["MinusDI"]: return "BUY", f"ADX={l['ADX']:.0f} uptrend"
    if l["ADX"] > 25 and l["PlusDI"] < l["MinusDI"]: return "SELL", f"ADX={l['ADX']:.0f} downtrend"
    return "HOLD", f"ADX={l['ADX']:.0f} weak"

def T10(df):
    l = df.iloc[-1]
    if pd.isna(l["SenkouA"]): return "HOLD", "n/a"
    t, b = max(l["SenkouA"], l["SenkouB"]), min(l["SenkouA"], l["SenkouB"])
    if l["Close"] > t and l["Tenkan"] > l["Kijun"]: return "BUY", "Above cloud"
    if l["Close"] < b: return "SELL", "Below cloud"
    return "HOLD", "In cloud"

def T11(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(p["DonchHigh"]): return "HOLD", "n/a"
    if l["Close"] > p["DonchHigh"] and l["VolRatio"] > 1.1: return "BUY", "Donchian breakout"
    if l["Close"] < p["DonchLow"] and l["VolRatio"] > 1.1: return "SELL", "Donchian breakdown"
    return "HOLD", "In range"

def T12(df):
    l = df.iloc[-1]
    if pd.isna(l["VWAP20"]): return "HOLD", "n/a"
    if l["Close"] > l["VWAP20"]: return "BUY", "Above VWAP"
    return "SELL", "Below VWAP"

def T13(df):
    l = df.iloc[-1]
    if pd.isna(l.get("CE_Stop")) or pd.isna(l.get("CE_Dir")): return "HOLD", "n/a"
    if l["CE_Dir"] == 1 and l["Close"] > l["CE_Stop"]: return "BUY", "CE long"
    if l["CE_Dir"] == -1 and l["Close"] < l["CE_Stop"]: return "SELL", "CE short"
    return "HOLD", "CE flip"

def TF1(df):
    try:
        l = df.iloc[-1]
        h50 = df["High"].tail(50).max(); l50 = df["Low"].tail(50).min()
        c = float(l["Close"])
        if c >= h50 * 0.99: return "BUY", "50d breakout ↑"
        if c <= l50 * 1.01: return "SELL", "50d breakdown ↓"
        return "HOLD", "In 50d range"
    except Exception: return "HOLD", "CTA err"

# ═══ MOMENTUM (12) ═══
def M1(df):
    l = df.iloc[-1]
    if pd.isna(l["RSI2"]): return "HOLD", "n/a"
    if l["RSI2"] < 8: return "BUY", f"RSI(2)={l['RSI2']:.0f} OS"
    if l["RSI2"] > 90: return "SELL", f"RSI(2)={l['RSI2']:.0f} OB"
    return "HOLD", f"RSI(2)={l['RSI2']:.0f}"

def M2(df):
    l = df.iloc[-1]
    if pd.isna(l["RSI14"]): return "HOLD", "n/a"
    if l["RSI14"] < 30: return "BUY", f"RSI={l['RSI14']:.0f} OS"
    if l["RSI14"] > 70: return "SELL", f"RSI={l['RSI14']:.0f} OB"
    return "HOLD", f"RSI={l['RSI14']:.0f}"

def M3(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["RSI14"]): return "HOLD", "n/a"
    if l["RSI14"] > 60 and l["Close"] > l["SMA20"] and l["RSI14"] > p["RSI14"]: return "BUY", "RSI rising"
    if l["RSI14"] < 40 and l["Close"] < l["SMA20"] and l["RSI14"] < p["RSI14"]: return "SELL", "RSI falling"
    return "HOLD", "RSI neutral"

def M4(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["MACD"]) or pd.isna(l["MACD_Sig"]): return "HOLD", "n/a"
    if l["MACD"] > l["MACD_Sig"] and p["MACD"] <= p["MACD_Sig"]: return "BUY", "MACD bull cross"
    if l["MACD"] < l["MACD_Sig"] and p["MACD"] >= p["MACD_Sig"]: return "SELL", "MACD bear cross"
    return "HOLD", "No cross"

def M5(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["MACD_Hist"]): return "HOLD", "n/a"
    if l["MACD_Hist"] > 0 and p["MACD_Hist"] <= 0: return "BUY", "Hist +"
    if l["MACD_Hist"] < 0 and p["MACD_Hist"] >= 0: return "SELL", "Hist −"
    return "HOLD", "Hist neutral"

def M6(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["StochK"]): return "HOLD", "n/a"
    if l["StochK"] < 20 and l["StochK"] > p["StochK"]: return "BUY", "Stoch OS"
    if l["StochK"] > 80 and l["StochK"] < p["StochK"]: return "SELL", "Stoch OB"
    return "HOLD", f"Stoch K={l['StochK']:.0f}"

def M7(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["StochRSI_K"]): return "HOLD", "n/a"
    if l["StochRSI_K"] < 20 and l["StochRSI_K"] > p["StochRSI_K"]: return "BUY", "StochRSI OS"
    if l["StochRSI_K"] > 80 and l["StochRSI_K"] < p["StochRSI_K"]: return "SELL", "StochRSI OB"
    return "HOLD", "Neutral"

def M8(df):
    l = df.iloc[-1]
    if pd.isna(l["CCI"]): return "HOLD", "n/a"
    if l["CCI"] > 100: return "BUY", f"CCI={l['CCI']:.0f}"
    if l["CCI"] < -100: return "SELL", f"CCI={l['CCI']:.0f}"
    return "HOLD", f"CCI={l['CCI']:.0f}"

def M9(df):
    l = df.iloc[-1]
    if pd.isna(l["WilliamsR"]): return "HOLD", "n/a"
    if l["WilliamsR"] < -80: return "BUY", "W%R OS"
    if l["WilliamsR"] > -20: return "SELL", "W%R OB"
    return "HOLD", f"W%R={l['WilliamsR']:.0f}"

def M10(df):
    l = df.iloc[-1]
    if pd.isna(l["ROC"]): return "HOLD", "n/a"
    if l["ROC"] > 5: return "BUY", f"ROC={l['ROC']:.1f}%"
    if l["ROC"] < -5: return "SELL", f"ROC={l['ROC']:.1f}%"
    return "HOLD", f"ROC={l['ROC']:.1f}%"

def M11(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["KST"]): return "HOLD", "n/a"
    if l["KST"] > 0 and l["KST"] > p["KST"]: return "BUY", "KST rising"
    if l["KST"] < 0 and l["KST"] < p["KST"]: return "SELL", "KST falling"
    return "HOLD", "KST neutral"

def M12(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["TSI"]): return "HOLD", "n/a"
    if l["TSI"] > 0 and l["TSI"] > p["TSI"]: return "BUY", "TSI rising"
    if l["TSI"] < 0 and l["TSI"] < p["TSI"]: return "SELL", "TSI falling"
    return "HOLD", "TSI neutral"

# ═══ MEAN REVERSION (8) ═══
def R1(df):
    l = df.iloc[-1]
    if pd.isna(l["BB_Lower"]): return "HOLD", "n/a"
    if l["Close"] <= l["BB_Lower"]: return "BUY", "At lower BB"
    if l["Close"] >= l["BB_Upper"]: return "SELL", "At upper BB"
    return "HOLD", "Inside BB"

def R2(df):
    l = df.iloc[-1]
    if pd.isna(l["BB_Width"]): return "HOLD", "n/a"
    if l["BB_Width"] < 2 and l["BB_PctB"] > 0.5: return "BUY", "BB squeeze ↑"
    if l["BB_Width"] < 2 and l["BB_PctB"] < 0.5: return "SELL", "BB squeeze ↓"
    return "HOLD", "Normal BB"

def R3(df):
    l = df.iloc[-1]
    if pd.isna(l["KC_Lower"]): return "HOLD", "n/a"
    if l["Close"] <= l["KC_Lower"]: return "BUY", "At lower Keltner"
    if l["Close"] >= l["KC_Upper"]: return "SELL", "At upper Keltner"
    return "HOLD", "Inside Keltner"

def R4(df):
    l = df.iloc[-1]
    if pd.isna(l["ZScore"]): return "HOLD", "n/a"
    if l["ZScore"] < -2: return "BUY", f"Z={l['ZScore']:.2f} OS"
    if l["ZScore"] > 2: return "SELL", f"Z={l['ZScore']:.2f} OB"
    return "HOLD", f"Z={l['ZScore']:.2f}"

def R5(df):
    l = df.iloc[-1]
    if pd.isna(l["VWAP20"]): return "HOLD", "n/a"
    diff = (l["Close"] / l["VWAP20"] - 1) * 100
    if diff < -2: return "BUY", "Below VWAP −2%"
    if diff > 2: return "SELL", "Above VWAP +2%"
    return "HOLD", "Near VWAP"

def R6(df):
    l = df.iloc[-1]
    if pd.isna(l["RSI14"]): return "HOLD", "n/a"
    if l["RSI14"] < 20: return "BUY", "RSI capitulation"
    if l["RSI14"] > 80: return "SELL", "RSI euphoria"
    return "HOLD", "RSI mid"

def R7(df):
    try:
        zone, score = fib_position(df, 120)
        if score >= 8.5: return "BUY", f"Fib {zone}"
        if score <= 3.5: return "SELL", f"Fib {zone}"
        return "HOLD", f"Fib {zone}"
    except Exception: return "HOLD", "Fib n/a"

def SA1(df):
    try:
        l = df.iloc[-1]; c = float(l["Close"]); sma20 = l.get("SMA20")
        if pd.isna(sma20): return "HOLD", "n/a"
        dev = (c / sma20 - 1) * 100; vr = l.get("VolRatio", 1.0)
        if dev < -5 and vr > 1.5: return "BUY", f"Oversold rev {dev:.1f}%"
        if dev > 5 and vr > 1.5: return "SELL", f"Overbought rev {dev:.1f}%"
        return "HOLD", f"Dev {dev:.1f}%"
    except Exception: return "HOLD", "StatArb err"

# ═══ VOLUME (7) ═══
def V1(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if l["OBV"] > p["OBV"] and l["Close"] > p["Close"]: return "BUY", "OBV + price up"
    if l["OBV"] < p["OBV"] and l["Close"] < p["Close"]: return "SELL", "OBV + price down"
    return "HOLD", "OBV diverging"

def V2(df):
    l = df.iloc[-1]
    if pd.isna(l["VolRatio"]): return "HOLD", "n/a"
    if l["VolRatio"] > 2 and l["Close"] > df["Close"].iloc[-2]: return "BUY", f"Vol {l['VolRatio']:.1f}x up"
    if l["VolRatio"] > 2 and l["Close"] < df["Close"].iloc[-2]: return "SELL", f"Vol {l['VolRatio']:.1f}x down"
    return "HOLD", "Normal volume"

def V3(df):
    l = df.iloc[-1]
    if pd.isna(l["MFI"]): return "HOLD", "n/a"
    if l["MFI"] < 20: return "BUY", "MFI OS"
    if l["MFI"] > 80: return "SELL", "MFI OB"
    return "HOLD", f"MFI={l['MFI']:.0f}"

def V4(df):
    l = df.iloc[-1]
    if pd.isna(l["CMF"]): return "HOLD", "n/a"
    if l["CMF"] > 0.1: return "BUY", "CMF accum"
    if l["CMF"] < -0.1: return "SELL", "CMF distrib"
    return "HOLD", f"CMF={l['CMF']:.2f}"

def V5(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["ForceIdx"]): return "HOLD", "n/a"
    if l["ForceIdx"] > 0 and l["ForceIdx"] > p["ForceIdx"]: return "BUY", "Force rising"
    if l["ForceIdx"] < 0 and l["ForceIdx"] < p["ForceIdx"]: return "SELL", "Force falling"
    return "HOLD", "Force neutral"

def V6(df):
    l = df.iloc[-1]
    if pd.isna(l["VolRatio"]): return "HOLD", "n/a"
    if l["VolRatio"] > 3 and l["IsGreen"]: return "BUY", "Volume spike + green"
    if l["VolRatio"] > 3 and not l["IsGreen"]: return "SELL", "Volume spike + red"
    return "HOLD", "No spike"

def V7(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["CMF"]): return "HOLD", "n/a"
    if l["CMF"] > 0 and l["OBV"] > p["OBV"]: return "BUY", "Accumulation"
    if l["CMF"] < 0 and l["OBV"] < p["OBV"]: return "SELL", "Distribution"
    return "HOLD", "Neutral flow"

# ═══ VOLATILITY (3) ═══
def X1(df):
    l = df.iloc[-1]
    if pd.isna(l["ATR"]) or pd.isna(l["SMA20"]): return "HOLD", "n/a"
    if l["Close"] > l["SMA20"] + 1.5 * l["ATR"]: return "BUY", "ATR breakout ↑"
    if l["Close"] < l["SMA20"] - 1.5 * l["ATR"]: return "SELL", "ATR breakout ↓"
    return "HOLD", "Within ATR band"

def X2(df):
    l = df.iloc[-1]
    if pd.isna(l["BB_Width"]): return "HOLD", "n/a"
    avg_w = df["BB_Width"].tail(50).mean()
    if pd.isna(avg_w): return "HOLD", "n/a"
    if l["BB_Width"] > avg_w * 1.8: return "BUY", "Volatility expansion"
    if l["BB_Width"] < avg_w * 0.5: return "HOLD", "Volatility contraction"
    return "HOLD", "Normal volatility"

def X3(df):
    l, p = df.iloc[-1], df.iloc[-2]
    if pd.isna(l["KC_Upper"]): return "HOLD", "n/a"
    if l["Close"] > l["KC_Upper"] and p["Close"] <= p["KC_Upper"]: return "BUY", "Keltner breakout ↑"
    if l["Close"] < l["KC_Lower"] and p["Close"] >= p["KC_Lower"]: return "SELL", "Keltner breakout ↓"
    return "HOLD", "Inside Keltner"

# ═══ CANDLE (8) ═══
def C1(df): return ("BUY", "Bullish Engulfing") if engulfing(df, -1) else ("HOLD", "No pattern")
def C2(df): return ("BUY", "Hammer") if hammer(df, -1) else ("HOLD", "No pattern")
def C3(df): return ("BUY", "Morning Star") if morning_star(df, -1) else ("HOLD", "No pattern")
def C4(df): return ("BUY", "Three White Soldiers") if three_white_soldiers(df, -1) else ("HOLD", "No pattern")
def C5(df): return ("BUY", "Bullish Harami") if bullish_harami(df, -1) else ("HOLD", "No pattern")
def C6(df): return ("BUY", "Bullish Marubozu") if marubozu(df, -1) else ("HOLD", "No pattern")
def C7(df): return ("HOLD", "Doji") if doji(df, -1) else ("HOLD", "No Doji")

def C8(df):
    rsi_last = df["RSI14"].iloc[-1] if "RSI14" in df.columns else None
    if rsi_last is None or pd.isna(rsi_last): return "HOLD", "n/a"
    if doji(df, -1) and rsi_last < 40: return "BUY", "Doji + OS"
    if doji(df, -1) and rsi_last > 60: return "SELL", "Doji + OB"
    return "HOLD", "No pattern"

# ═══ BREAKOUT (5) ═══
def B1(df):
    l = df.iloc[-1]
    if pd.isna(l["High52W"]): return "HOLD", "n/a"
    if l["Close"] >= l["High52W"] * 0.99: return "BUY", "Near 52W high"
    if l["Close"] <= l["Low52W"] * 1.01: return "SELL", "Near 52W low"
    return "HOLD", "Mid-range"

def B2(df):
    l = df.iloc[-1]
    if pd.isna(l["Low52W"]): return "HOLD", "n/a"
    if l["Close"] <= l["Low52W"] * 1.02: return "BUY", "Bounce near 52W low"
    return "HOLD", "Above low"

def B3(df):
    l = df.iloc[-1]
    if pd.isna(l["PrevDayHigh"]): return "HOLD", "n/a"
    if l["Close"] > l["PrevDayHigh"]: return "BUY", "Above prev day H"
    if l["Close"] < l["PrevDayLow"]: return "SELL", "Below prev day L"
    return "HOLD", "In range"

def B4(df):
    l = df.iloc[-1]
    h20 = df["High"].tail(20).max()
    if pd.isna(h20): return "HOLD", "n/a"
    if l["Close"] > h20 * 0.99 and l["VolRatio"] > 1.5: return "BUY", "20d high + volume"
    return "HOLD", "No breakout"

def B5(df):
    l = df.iloc[-1]
    c = round(l["Close"])
    if c % 1000 < 20: return "BUY", "Round number support"
    if c % 1000 > 980: return "SELL", "Round number resistance"
    return "HOLD", "Not at round"

# ═══ COMPOSITE (2) ═══
def S1(df):
    msc_, lbl, _ = mscore(df)
    if lbl == "Insufficient" or lbl == "No Data": return "HOLD", "n/a"
    if msc_ >= 8.0: return "BUY", f"Super Signal {msc_}"
    if msc_ <= 3.0: return "SELL", f"Super Signal {msc_}"
    return "HOLD", f"Score {msc_}"

def S2(df):
    l = df.iloc[-1]
    s = 0; tot = 0
    if pd.notna(l.get("ST_Dir")) and int(l["ST_Dir"]) != 0:
        tot += 1
        if l["ST_Dir"] == 1: s += 1
    if pd.notna(l.get("MACD")) and pd.notna(l.get("MACD_Sig")):
        tot += 1
        if l["MACD"] > l["MACD_Sig"]: s += 1
    if pd.notna(l.get("RSI14")):
        tot += 1
        if l["RSI14"] > 50: s += 1
    if pd.notna(l.get("ADX")):
        tot += 1
        if l["ADX"] > 20 and l["PlusDI"] > l["MinusDI"]: s += 1
    if pd.notna(l.get("SMA50")):
        tot += 1
        if l["Close"] > l["SMA50"]: s += 1
    if tot < 3: return "HOLD", "n/a"
    if s >= 4: return "BUY", f"Multi-confirm {s}/{tot}"
    if s <= 1: return "SELL", f"Multi-confirm {s}/{tot}"
    return "HOLD", f"Multi-confirm {s}/{tot}"

# ═══ ALPHA / BETA (10) ═══
# v6.3.1: module-level _AB_CACHE dict removed.
#   Why: on a multi-user Streamlit server a process-global dict leaks results
#   across sessions; it also survives script reruns in surprising ways and the
#   old key (len, first, last, close) could collide across tickers.
#   Now: prefer st.session_state (main-thread UI paths). Fall back to a small
#   process-local lru-style dict only when session_state is unavailable
#   (e.g. worker thread) — still bounded, still keyed by a stronger fingerprint.

def _ab_fingerprint(df):
    """Stronger identity than (len, first, last, close). Samples mid-point and
    uses a coarse checksum of the close series so distinct tickers rarely collide."""
    try:
        closes = df["Close"].to_numpy(dtype=float, copy=False)
        n = len(closes)
        if n == 0:
            return None
        mid = n // 2
        # cheap stable checksum (not cryptographic)
        step = max(1, n // 32)
        checksum = 0.0
        for i in range(0, n, step):
            checksum = (checksum * 31.0 + float(closes[i])) % 1_000_000.0
        return (n,
                str(df.index[0]), str(df.index[-1]),
                round(float(closes[0]), 4),
                round(float(closes[mid]), 4),
                round(float(closes[-1]), 4),
                round(checksum, 4))
    except Exception:
        return None

# Bounded process-local fallback (worker threads / non-Streamlit contexts).
_AB_FALLBACK = {}
_AB_FALLBACK_MAX = 256

def _ab(df):
    """Alpha/beta with session-scoped cache when available, else bounded fallback."""
    fp = _ab_fingerprint(df)
    # 1) Streamlit session cache (preferred — isolated per browser session)
    try:
        cache = st.session_state.setdefault("_ab_cache", {})
        if fp is not None and fp in cache:
            return cache[fp]
        result = compute_alpha_beta(df)
        if fp is not None:
            cache[fp] = result
            # soft bound so a long session doesn't grow forever
            if len(cache) > 256:
                # drop arbitrary oldest-ish half
                for k in list(cache.keys())[:128]:
                    cache.pop(k, None)
        return result
    except Exception:
        # Outside Streamlit script context (e.g. ThreadPool worker)
        pass
    # 2) Process-local bounded fallback
    try:
        if fp is not None and fp in _AB_FALLBACK:
            return _AB_FALLBACK[fp]
        result = compute_alpha_beta(df)
        if fp is not None:
            _AB_FALLBACK[fp] = result
            if len(_AB_FALLBACK) > _AB_FALLBACK_MAX:
                _AB_FALLBACK.clear()
        return result
    except Exception as e:
        logging.warning(f"_ab: {e}")
        return None

def AB1(df):
    ab = _ab(df)
    if ab is None or ab.get("alpha") is None: return "HOLD", "A/B n/a"
    m12 = None
    try:
        if len(df) >= 200:
            m12 = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-200]) - 1) * 100
    except Exception: pass
    if ab["alpha"] > 5 and m12 and m12 > 10:
        return "BUY", f"α {ab['alpha']:.1f}% + Mom {m12:.0f}%"
    if ab["alpha"] < -5 and m12 and m12 < -10:
        return "SELL", f"α {ab['alpha']:.1f}% Mom {m12:.0f}%"
    return "HOLD", f"α {ab['alpha']:.1f}%"

def AB2(df):
    ab = _ab(df)
    if ab is None or ab.get("alpha") is None: return "HOLD", "A/B n/a"
    roe = df.iloc[-1].get("ROE")
    roe_ok = pd.notna(roe) and float(roe) >= 15
    if ab["alpha"] > 0 and ab["sharpe"] > 0.5 and roe_ok:
        return "BUY", f"α {ab['alpha']:.1f}% Sharpe {ab['sharpe']:.2f} ROE {float(roe):.0f}%"
    if ab["alpha"] < -5 or ab["sharpe"] < -0.5:
        return "SELL", "Weak α/Sharpe"
    return "HOLD", f"α {ab['alpha']:.1f}%"

def AB3(df):
    ab = _ab(df)
    if ab is None or ab.get("info_ratio") is None or ab.get("max_dd") is None: return "HOLD", "A/B n/a"
    if ab["info_ratio"] > 0.3 and ab["max_dd"] > -25:
        return "BUY", f"IR {ab['info_ratio']:.2f} DD {ab['max_dd']:.0f}%"
    if ab["info_ratio"] < -0.3 or ab["max_dd"] < -40:
        return "SELL", f"IR {ab['info_ratio']:.2f} DD {ab['max_dd']:.0f}%"
    return "HOLD", f"IR {ab['info_ratio']:.2f}"

def AB4(df):
    """Alpha Asymmetric — guards None capture ratios (Part-1 fix)."""
    ab = _ab(df)
    if ab is None: return "HOLD", "A/B n/a"
    up = ab.get("up_capture"); dn = ab.get("down_capture")
    if up is None or dn is None: return "HOLD", "A/B n/a"
    if ab.get("alpha") is None: return "HOLD", "A/B n/a"
    asym = up - dn
    if ab["alpha"] > 3 and asym > 10:
        return "BUY", f"α {ab['alpha']:.1f}% Up/Dn {up:.0f}/{dn:.0f}"
    if ab["alpha"] < -3 and asym < -10:
        return "SELL", f"α {ab['alpha']:.1f}% asym {asym:.0f}"
    return "HOLD", f"Asym {asym:.0f}"

def AB5(df):
    ab = _ab(df)
    if ab is None or ab.get("alpha") is None or ab.get("sortino") is None: return "HOLD", "A/B n/a"
    if ab["alpha"] > 0 and ab["sortino"] > 0.5:
        return "BUY", f"α {ab['alpha']:.1f}% Sortino {ab['sortino']:.2f}"
    if ab["alpha"] < -3 or ab["sortino"] < -0.3:
        return "SELL", f"α {ab['alpha']:.1f}% Sortino {ab['sortino']:.2f}"
    return "HOLD", f"Sortino {ab['sortino']:.2f}"

def AB6(df):
    ab = _ab(df)
    if ab is None or ab.get("beta") is None or ab.get("alpha") is None: return "HOLD", "A/B n/a"
    if ab["beta"] < 0.7 and ab["alpha"] >= 0:
        return "BUY", f"Defensive β={ab['beta']:.2f} α={ab['alpha']:.1f}%"
    if ab["beta"] > 1.5 and ab["alpha"] < 0:
        return "SELL", f"High β={ab['beta']:.2f} α={ab['alpha']:.1f}%"
    return "HOLD", f"β={ab['beta']:.2f}"

def AB7(df):
    ab = _ab(df)
    if ab is None or ab.get("beta") is None or ab.get("alpha") is None: return "HOLD", "A/B n/a"
    if 0.8 <= ab["beta"] <= 1.2 and ab["alpha"] > 0:
        return "BUY", f"β={ab['beta']:.2f} α={ab['alpha']:.1f}%"
    if ab["alpha"] < -5:
        return "SELL", f"Weak α={ab['alpha']:.1f}%"
    return "HOLD", f"β={ab['beta']:.2f}"

def AB8(df):
    ab = _ab(df)
    if ab is None or ab.get("beta") is None or ab.get("alpha") is None: return "HOLD", "A/B n/a"
    if ab["beta"] > 1.2 and ab["alpha"] > 5:
        return "BUY", f"β={ab['beta']:.2f} α={ab['alpha']:.1f}%"
    if ab["beta"] > 1.2 and ab["alpha"] < -5:
        return "SELL", "High β with negative α"
    return "HOLD", f"β={ab['beta']:.2f}"

def AB9(df):
    ab = _ab(df)
    if ab is None or ab.get("beta") is None or ab.get("stock_annual") is None: return "HOLD", "A/B n/a"
    try:
        rf = 6.0
        if abs(ab["beta"]) > 0.1:
            treynor = (ab["stock_annual"] - rf) / ab["beta"]
        else:
            treynor = 0.0
        if treynor > 8: return "BUY", f"Treynor {treynor:.1f}"
        if treynor < -3: return "SELL", f"Treynor {treynor:.1f}"
        return "HOLD", f"Treynor {treynor:.1f}"
    except Exception:
        return "HOLD", "Treynor n/a"

def AB10(df):
    ab = _ab(df)
    if ab is None or ab.get("beta") is None or ab.get("alpha") is None: return "HOLD", "A/B n/a"
    if ab["beta"] > 1.0 and ab["alpha"] < -5:
        return "SELL", f"Risk w/o reward β={ab['beta']:.2f} α={ab['alpha']:.1f}%"
    if ab["beta"] < 0.8 and ab["alpha"] > 5:
        return "BUY", f"Best asymmetry β={ab['beta']:.2f} α={ab['alpha']:.1f}%"
    return "HOLD", f"β={ab['beta']:.2f} α={ab['alpha']:.1f}%"

# ═══ GURU (20) ═══
def _norm_de(v):
    if v is None or pd.isna(v): return v
    try:
        v = float(v)
        if v > 10: v = v / 100
        return v
    except Exception: return v

def GR1(df):
    try:
        l = df.iloc[-1]
        pe = l.get("PE"); pb = l.get("PB"); cr = l.get("CurrentRatio")
        de = _norm_de(l.get("DebtEquity")); eps = l.get("TrailingEPS")
        sig = 0; tot = 0
        if pd.notna(pe): tot += 1; sig += 1 if 0 < pe <= 15 else 0
        if pd.notna(pb): tot += 1; sig += 1 if 0 < pb <= 1.5 else 0
        if pd.notna(cr): tot += 1; sig += 1 if cr >= 2.0 else 0
        if pd.notna(de): tot += 1; sig += 1 if de <= 0.5 else 0
        if pd.notna(eps): tot += 1; sig += 1 if eps > 0 else 0
        if tot < 2: return "HOLD", "Graham n/a"
        r = sig / tot
        if r >= 0.8: return "BUY", f"Graham defensive {sig}/{tot}"
        if r <= 0.3: return "SELL", f"Weak Graham {sig}/{tot}"
        return "HOLD", f"Graham {sig}/{tot}"
    except Exception: return "HOLD", "Graham err"

def SC1(df):
    try:
        l = df.iloc[-1]
        ca = l.get("CurrentAssets"); tl = l.get("TotalLiabilities")
        mc = l.get("MarketCap"); c = float(l["Close"])
        if (pd.notna(ca) and pd.notna(tl) and pd.notna(mc) and mc > 0 and c > 0):
            ncav = ca - tl
            shares = mc / c if c > 0 else 0
            ncav_ps = ncav / shares if shares > 0 else 0
            ratio = ncav_ps / c if c > 0 else 0
            if ratio > 1.5: return "BUY", f"Net-net {ratio:.2f}x NCAV"
            if ratio > 1.0: return "BUY", f"Near NCAV {ratio:.2f}x"
            if ratio > 0:
                if ratio < 0.5: return "SELL", f"P/NCAV {1/ratio:.2f}x"
                return "HOLD", f"NCAV ratio {ratio:.2f}x"
            return "SELL", "Negative NCAV"
        cr = l.get("CurrentRatio"); bv = l.get("BookValue")
        if pd.notna(cr) and pd.notna(bv) and bv > 0 and c > 0:
            ncav_ps = bv * max(cr - 1, 0) / 2.0
            ratio = ncav_ps / c
            if ratio > 1.5: return "BUY", f"Net-net proxy {ratio:.2f}x"
            if ratio > 1.0: return "BUY", f"Near NCAV {ratio:.2f}x"
            if ratio < 0.5: return "SELL", "Above NCAV proxy"
            return "HOLD", f"NCAV proxy {ratio:.2f}x"
        return "HOLD", "Schloss n/a"
    except Exception: return "HOLD", "Schloss err"

def TP1(df):
    try:
        l = df.iloc[-1]
        h52 = l.get("High52W"); c = float(l["Close"]); pe = l.get("PE")
        if pd.isna(h52) or h52 <= 0: return "HOLD", "n/a"
        dd = (c / h52 - 1) * 100
        if dd < -40 and pd.notna(pe) and 0 < pe < 12:
            return "BUY", f"Max pessimism DD={dd:.0f}% PE={pe:.1f}"
        if dd < -30 and pd.notna(pe) and 0 < pe < 15:
            return "BUY", f"Pessimism zone DD={dd:.0f}%"
        if dd > -5 and pd.notna(pe) and pe > 40:
            return "SELL", f"Euphoria PE={pe:.1f}"
        return "HOLD", f"DD={dd:.0f}%"
    except Exception: return "HOLD", "Templeton err"

def KL1(df):
    try:
        l = df.iloc[-1]
        fcf = l.get("FreeCashFlow"); mc = l.get("MarketCap")
        de = _norm_de(l.get("DebtEquity")); pb = l.get("PB")
        sig = 0; tot = 0
        if pd.notna(fcf) and pd.notna(mc) and mc > 0:
            tot += 1
            fcf_y = fcf / mc * 100
            sig += 1 if fcf_y > 5 else 0
        if pd.notna(de): tot += 1; sig += 1 if de < 0.5 else 0
        if pd.notna(pb): tot += 1; sig += 1 if 0 < pb < 1.5 else 0
        if tot == 0: return "HOLD", "Klarman n/a"
        if sig == tot: return "BUY", f"Margin of safety {sig}/{tot}"
        if sig == 0: return "SELL", f"No safety {sig}/{tot}"
        return "HOLD", f"Klarman {sig}/{tot}"
    except Exception: return "HOLD", "Klarman err"

def BF1(df):
    try:
        l = df.iloc[-1]; roe = l.get("ROE")
        if roe is None or pd.isna(roe): return "HOLD", "ROE n/a"
        fcf = l.get("FreeCashFlow"); de = _norm_de(l.get("DebtEquity"))
        eps_g = l.get("EPSGrowth")
        sig = 0; tot = 0
        if pd.notna(roe): tot += 1; sig += 1 if roe >= 15 else 0
        if pd.notna(fcf): tot += 1; sig += 1 if fcf > 0 else 0
        if pd.notna(de): tot += 1; sig += 1 if de <= 1.0 else 0
        if pd.notna(eps_g): tot += 1; sig += 1 if eps_g >= 10 else 0
        if tot == 0: return "HOLD", "Fund n/a"
        sc = sig / tot
        if sc >= 0.75: return "BUY", f"Buffett {sig}/{tot}"
        if sc <= 0.25: return "SELL", f"Weak Buffett {sig}/{tot}"
        return "HOLD", f"Partial {sig}/{tot}"
    except Exception: return "HOLD", "Buffett err"

def QC1(df):
    try:
        l = df.iloc[-1]; roce = l.get("ROCE")
        de = _norm_de(l.get("DebtEquity")); eps_g = l.get("EPSGrowth")
        if pd.isna(roce): return "HOLD", "ROCE n/a"
        sig = 0; tot = 1
        if roce >= 15: sig += 1
        if pd.notna(de): tot += 1; sig += 1 if de < 1 else 0
        if pd.notna(eps_g): tot += 1; sig += 1 if eps_g > 10 else 0
        if sig == tot: return "BUY", f"Compounder {sig}/{tot}"
        return "HOLD", f"Quality {sig}/{tot}"
    except Exception: return "HOLD", "QC err"

def GB1(df):
    try:
        l = df.iloc[-1]; ey = l.get("EarningsYield"); roc = l.get("ReturnOnCapital")
        if ey is None or roc is None or pd.isna(ey) or pd.isna(roc): return "HOLD", "Magic n/a"
        if ey > 0.08 and roc > 0.15: return "BUY", f"Magic EY={ey:.1%}"
        if ey < 0 or roc < 0: return "SELL", "Negative"
        return "HOLD", f"EY={ey:.1%}"
    except Exception: return "HOLD", "Magic err"

def PL1(df):
    try:
        l = df.iloc[-1]; pe = l.get("PE"); eps_g = l.get("EPSGrowth")
        de = _norm_de(l.get("DebtEquity"))
        if pe is None or eps_g is None or pd.isna(pe) or pd.isna(eps_g): return "HOLD", "GARP n/a"
        if eps_g <= 0: return "HOLD", "No growth"
        peg = pe / eps_g
        sig = 0; tot = 2
        if peg <= 1.0: sig += 1
        if eps_g >= 15: sig += 1
        if de is not None and pd.notna(de): tot += 1; sig += 1 if de <= 0.5 else 0
        if sig >= tot - 1 and sig >= 2: return "BUY", f"GARP PEG={peg:.2f}"
        return "HOLD", f"PEG={peg:.2f}"
    except Exception: return "HOLD", "GARP err"

def MK1(df):
    try:
        l = df.iloc[-1]
        lo52 = l.get("Low52W"); c = float(l["Close"])
        pe = l.get("PE"); pb = l.get("PB")
        if pd.isna(lo52) or lo52 <= 0: return "HOLD", "n/a"
        near_low = (c / lo52 - 1) * 100
        deep_val = ((pd.notna(pb) and 0 < pb < 1.0) or
                    (pd.notna(pe) and 0 < pe < 10))
        if near_low < 15 and deep_val:
            return "BUY", f"Distressed value {near_low:.0f}% above low"
        return "HOLD", "Marks n/a"
    except Exception: return "HOLD", "Marks err"

def BU1(df):
    try:
        l = df.iloc[-1]
        pe = l.get("PE"); pb = l.get("PB"); fcf = l.get("FreeCashFlow")
        mc = l.get("MarketCap")
        if pd.isna(pe) or pd.isna(mc) or mc <= 0: return "HOLD", "n/a"
        fcf_y = (fcf / mc * 100) if pd.notna(fcf) else 0
        if 0 < pe < 10 and fcf_y > 8 and pd.notna(pb) and pb < 1.5:
            return "BUY", f"Burry deep value PE={pe:.1f} FCF={fcf_y:.1f}%"
        return "HOLD", "Burry n/a"
    except Exception: return "HOLD", "Burry err"

def EH1(df):
    try:
        l = df.iloc[-1]
        roe = l.get("ROE"); om = l.get("OperatingMargin")
        cr = l.get("CurrentRatio"); de = _norm_de(l.get("DebtEquity"))
        fcf = l.get("FreeCashFlow")
        sig = 0; tot = 0
        if pd.notna(roe): tot += 1; sig += 1 if roe > 15 else 0
        if pd.notna(om): tot += 1; sig += 1 if om > 15 else 0
        if pd.notna(cr): tot += 1; sig += 1 if cr > 1.5 else 0
        if pd.notna(de): tot += 1; sig += 1 if de < 1 else 0
        if pd.notna(fcf): tot += 1; sig += 1 if fcf > 0 else 0
        if tot < 2: return "HOLD", "Einhorn n/a"
        if sig >= tot - 1 and sig >= 3: return "BUY", f"Quality forensic {sig}/{tot}"
        if sig <= 1: return "SELL", f"Red flags {sig}/{tot}"
        return "HOLD", f"Einhorn {sig}/{tot}"
    except Exception: return "HOLD", "Einhorn err"

def WH1(df):
    try:
        l = df.iloc[-1]
        pb = l.get("PB"); cr = l.get("CurrentRatio")
        if pd.isna(pb): return "HOLD", "Whitman n/a"
        if 0 < pb < 1.0 and (pd.isna(cr) or cr > 1.5):
            return "BUY", f"Below book PB={pb:.2f}"
        if pd.notna(pb) and pb < 1.5 and pd.notna(cr) and cr > 2:
            return "BUY", f"Asset-backed PB={pb:.2f} CR={cr:.1f}"
        if pd.notna(pb) and pb > 3: return "SELL", f"Expensive PB={pb:.2f}"
        return "HOLD", f"PB={pb:.2f}"
    except Exception: return "HOLD", "Whitman err"

def LV1(df):
    try:
        l = df.iloc[-1]
        vol = l.get("Volatility")
        if vol is None or pd.isna(vol) or vol == 0:
            ret = df["Close"].pct_change().dropna().tail(252)
            vol = float(ret.std() * np.sqrt(252) * 100) if len(ret) > 20 else None
        if vol is None: return "HOLD", "n/a"
        if vol < 25: return "BUY", f"Low vol {vol:.0f}%"
        if vol > 60: return "SELL", f"High vol {vol:.0f}%"
        return "HOLD", f"Vol {vol:.0f}%"
    except Exception: return "HOLD", "LowVol err"

def VF1(df):
    try:
        l = df.iloc[-1]
        pb = l.get("PB"); pe = l.get("PE"); ps = l.get("PS")
        sig = 0; tot = 0
        if pd.notna(pb): tot += 1; sig += 1 if 0 < pb < 1.5 else 0
        if pd.notna(pe): tot += 1; sig += 1 if 0 < pe < 15 else 0
        if pd.notna(ps): tot += 1; sig += 1 if 0 < ps < 2 else 0
        if tot == 0: return "HOLD", "Value n/a"
        r = sig / tot
        if r >= 0.67: return "BUY", f"Value factor {sig}/{tot}"
        if r <= 0.33: return "SELL", f"Growth-tilted {sig}/{tot}"
        return "HOLD", f"Value {sig}/{tot}"
    except Exception: return "HOLD", "Value err"

def MM1(df):
    try:
        l = df.iloc[-1]
        m12 = l.get("Momentum12M")
        if m12 is None or pd.isna(m12) or m12 == 0:
            if len(df) >= 200:
                m12 = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-200]) - 1) * 100
            else: return "HOLD", "n/a"
        ret = df["Close"].pct_change().dropna().tail(252)
        vol = float(ret.std() * np.sqrt(252) * 100) if len(ret) > 20 else 30
        sharpe = m12 / max(vol, 1)
        if m12 > 10 and sharpe > 0.5: return "BUY", f"Mom {m12:.0f}% Sharpe {sharpe:.2f}"
        if m12 < -10: return "SELL", f"Negative {m12:.0f}%"
        return "HOLD", f"Mom {m12:.0f}%"
    except Exception: return "HOLD", "Mom err"

def AQ1(df):
    try:
        l = df.iloc[-1]
        vs = ms = qs = vs2 = 0; nv = nm = nq = nv2 = 0
        pe = l.get("PE"); pb = l.get("PB")
        if pd.notna(pe): nv += 1; vs += 1 if pe < 25 else 0
        if pd.notna(pb): nv += 1; vs += 1 if pb < 3 else 0
        m12 = l.get("Momentum12M")
        if pd.notna(m12): nm += 1; ms += 1 if m12 > 0 else 0
        roe = l.get("ROE")
        if pd.notna(roe): nq += 1; qs += 1 if roe > 15 else 0
        vol = l.get("Volatility")
        if pd.notna(vol): nv2 += 1; vs2 += 1 if vol < 30 else 0
        tn = nv + nm + nq + nv2
        if tn == 0: return "HOLD", "Factor n/a"
        ts = vs + ms + qs + vs2; r = ts / tn
        if r >= 0.75: return "BUY", f"Multi-Factor {ts}/{tn}"
        if r <= 0.25: return "SELL", f"Weak {ts}/{tn}"
        return "HOLD", f"Factors {ts}/{tn}"
    except Exception: return "HOLD", "AQR err"

def TB1(df):
    try:
        l = df.iloc[-1]
        ret = df["Close"].pct_change().dropna()
        if len(ret) < 60: return "HOLD", "n/a"
        skew = float(ret.skew()); kurt = float(ret.kurtosis())
        c = float(l["Close"]); sma200 = l.get("SMA200")
        above_200 = pd.notna(sma200) and c > sma200
        if above_200 and (skew > 0 or kurt > 3):
            return "BUY", f"Positive asymmetry skew={skew:.2f}"
        if not above_200 and skew < -0.5:
            return "SELL", f"Negative skew {skew:.2f}"
        return "HOLD", f"Skew={skew:.2f}"
    except Exception: return "HOLD", "Barbell err"

def AW1(df):
    try:
        ret = df["Close"].pct_change().dropna()
        if len(ret) < 60: return "HOLD", "n/a"
        vol = float(ret.std() * np.sqrt(252) * 100)
        tail = df["Close"].tail(252)
        dd = (float(tail.min()) / float(tail.max()) - 1) * 100 if len(tail) else 0
        y1 = ((float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-200]) - 1) * 100
              if len(df) >= 200 else 0)
        if vol < 25 and dd > -20 and y1 > 0:
            return "BUY", f"All-weather safe vol={vol:.0f}%"
        if vol > 50 and dd < -40:
            return "SELL", f"Fragile vol={vol:.0f}%"
        return "HOLD", f"Vol={vol:.0f}% DD={dd:.0f}%"
    except Exception: return "HOLD", "AllWeather err"

def CA1(df):
    try:
        ret = df["Close"].pct_change().dropna()
        if len(ret) < 60: return "HOLD", "n/a"
        worst = float(ret[ret < ret.quantile(0.1)].mean()) * 100
        best = float(ret[ret > ret.quantile(0.9)].mean()) * 100
        if worst > -3 and best > 3:
            return "BUY", f"Crisis-resilient down={worst:.1f}% up={best:.1f}%"
        if worst < -6: return "SELL", f"Fragile down={worst:.1f}%"
        return "HOLD", f"Tail down={worst:.1f}%"
    except Exception: return "HOLD", "CrisisAlpha err"

def KC1(df):
    try:
        l = df.iloc[-1]
        cr = l.get("CurrentRatio"); qr = l.get("QuickRatio")
        de = _norm_de(l.get("DebtEquity")); fcf = l.get("FreeCashFlow")
        sig = 0; tot = 0
        if pd.notna(cr): tot += 1; sig += 1 if cr > 2 else 0
        if pd.notna(qr): tot += 1; sig += 1 if qr > 1.5 else 0
        if pd.notna(de): tot += 1; sig += 1 if de < 0.5 else 0
        if pd.notna(fcf): tot += 1; sig += 1 if fcf > 0 else 0
        if tot < 2: return "HOLD", "Cash n/a"
        if sig == tot: return "BUY", f"Cash fortress {sig}/{tot}"
        if sig <= 1: return "SELL", f"Weak cash {sig}/{tot}"
        return "HOLD", f"Cash {sig}/{tot}"
    except Exception: return "HOLD", "KlarmanCash err"


def MG1(df):
    """Munger — quality business at fair price."""
    try:
        l = df.iloc[-1]
        roe = l.get("ROE"); de = _norm_de(l.get("DebtEquity"))
        om = l.get("OperatingMargin"); pe = l.get("PE")
        sig = 0; tot = 0
        if pd.notna(roe): tot += 1; sig += 1 if roe >= 15 else 0
        if pd.notna(de): tot += 1; sig += 1 if de <= 0.5 else 0
        if pd.notna(om): tot += 1; sig += 1 if om >= 15 else 0
        if pd.notna(pe): tot += 1; sig += 1 if 0 < pe <= 25 else 0
        if tot < 2: return "HOLD", "Munger n/a"
        r = sig / tot
        if r >= 0.75: return "BUY", f"Quality-at-fair-price {sig}/{tot}"
        if r <= 0.25: return "SELL", f"Low quality {sig}/{tot}"
        return "HOLD", f"Munger {sig}/{tot}"
    except Exception: return "HOLD", "Munger err"

def FI1(df):
    """Fisher — growth scuttlebutt proxy."""
    try:
        l = df.iloc[-1]
        eps_g = l.get("EPSGrowth"); rev_g = l.get("RevenueGrowth")
        om = l.get("OperatingMargin"); pe = l.get("PE")
        sig = 0; tot = 0
        if pd.notna(eps_g): tot += 1; sig += 1 if eps_g >= 15 else 0
        if pd.notna(rev_g): tot += 1; sig += 1 if rev_g >= 10 else 0
        if pd.notna(om): tot += 1; sig += 1 if om >= 12 else 0
        if pd.notna(pe): tot += 1; sig += 1 if 0 < pe <= 40 else 0
        if tot < 2: return "HOLD", "Fisher n/a"
        r = sig / tot
        if r >= 0.75: return "BUY", f"Growth quality {sig}/{tot}"
        if r <= 0.25: return "SELL", f"Weak growth {sig}/{tot}"
        return "HOLD", f"Fisher {sig}/{tot}"
    except Exception: return "HOLD", "Fisher err"

# ═══ STRATEGY LIBRARY (89 total) ═══
STRAT_LIBRARY = [
    ("SMA 20/50 Cross", "Trend", T1, 1.2, "Simple moving average crossover"),
    ("SMA 50/200 Golden", "Trend", T2, 1.8, "Long-term trend regime"),
    ("EMA 9/21 Cross", "Trend", T3, 1.0, "Fast EMA crossover"),
    ("EMA 20/50 Cross", "Trend", T4, 1.2, "Medium EMA crossover"),
    ("Hull MA Cross", "Trend", T5, 1.1, "Low-lag Hull moving average"),
    ("Supertrend", "Trend", T6, 1.3, "ATR trend follower"),
    ("SuperAI Magic Trend", "Trend", T7, 1.3, "Supertrend + EMA hybrid"),
    ("PSAR Flip", "Trend", T8, 1.0, "Parabolic SAR direction"),
    ("ADX Trend", "Trend", T9, 1.2, "Trend strength filter"),
    ("Ichimoku Cloud", "Trend", T10, 1.4, "Multi-line cloud"),
    ("Donchian Breakout", "Trend", T11, 1.1, "20-day range breakout"),
    ("VWAP Trend", "Trend", T12, 1.0, "Price vs VWAP"),
    ("Chandelier Exit (Everget)", "Trend", T13, 1.5, "ATR trailing stop"),
    ("CTA 50d Breakout", "Trend", TF1, 1.3, "Managed futures channel"),
    ("RSI(2) Extreme", "Momentum", M1, 1.0, "Short-term OS/OB"),
    ("RSI(14) Standard", "Momentum", M2, 0.9, "Classic RSI"),
    ("RSI Trend", "Momentum", M3, 1.0, "RSI + trend"),
    ("MACD Cross", "Momentum", M4, 1.2, "MACD crossover"),
    ("MACD Histogram", "Momentum", M5, 1.0, "Histogram flip"),
    ("Stochastic", "Momentum", M6, 0.9, "%K / %D oscillator"),
    ("Stochastic RSI", "Momentum", M7, 1.0, "Stoch applied to RSI"),
    ("CCI", "Momentum", M8, 0.8, "Commodity Channel Index"),
    ("Williams %R", "Momentum", M9, 0.8, "Williams percent range"),
    ("ROC", "Momentum", M10, 0.9, "Rate of change"),
    ("KST", "Momentum", M11, 1.0, "Know Sure Thing"),
    ("TSI", "Momentum", M12, 1.0, "True Strength Index"),
    ("Bollinger Reversion", "Mean Rev", R1, 1.0, "Price vs BB bands"),
    ("Bollinger Squeeze", "Mean Rev", R2, 0.9, "Volatility contraction"),
    ("Keltner Reversion", "Mean Rev", R3, 1.0, "Price vs Keltner"),
    ("Z-Score Reversion", "Mean Rev", R4, 1.0, "Statistical reversion"),
    ("VWAP Reversion", "Mean Rev", R5, 0.9, "Distance from VWAP"),
    ("RSI Capitulation", "Mean Rev", R6, 0.8, "RSI extremes"),
    ("Fibonacci Zone", "Mean Rev", R7, 1.3, "Fibonacci position"),
    ("Stat Arb Reversal", "Mean Rev", SA1, 1.2, "Short-term reversal"),
    ("OBV Trend", "Volume", V1, 1.0, "On-balance volume"),
    ("Volume Breakout", "Volume", V2, 1.1, "Volume > 2× avg"),
    ("MFI", "Volume", V3, 0.9, "Money Flow Index"),
    ("Chaikin MF", "Volume", V4, 0.9, "Accum/distribution"),
    ("Force Index", "Volume", V5, 0.8, "Elder's force index"),
    ("Volume Spike", "Volume", V6, 1.0, "Volume > 3× avg"),
    ("Accum/Distribute", "Volume", V7, 0.9, "CMF + OBV combined"),
    ("ATR Breakout", "Volatility", X1, 1.1, "Price > 1.5 ATR"),
    ("Volatility Expansion", "Volatility", X2, 0.9, "BB width expanding"),
    ("Keltner Breakout", "Volatility", X3, 1.0, "Keltner breach"),
    ("Bullish Engulfing", "Candle", C1, 1.2, "Green engulfs red"),
    ("Hammer", "Candle", C2, 1.1, "Long lower shadow"),
    ("Morning Star", "Candle", C3, 1.3, "3-candle reversal"),
    ("Three White Soldiers", "Candle", C4, 1.2, "3 rising greens"),
    ("Bullish Harami", "Candle", C5, 1.1, "Inside bar reversal"),
    ("Bullish Marubozu", "Candle", C6, 1.1, "Long green no shadows"),
    ("Doji", "Candle", C7, 0.7, "Indecision candle"),
    ("Doji + Trend", "Candle", C8, 0.9, "Doji with RSI context"),
    ("52W High/Low", "Breakout", B1, 1.2, "Near annual H/L"),
    ("52W Low Bounce", "Breakout", B2, 1.0, "Bounce near 52W low"),
    ("Prev Day H/L", "Breakout", B3, 1.0, "Prev day range"),
    ("Opening Range", "Breakout", B4, 1.0, "20d high + volume"),
    ("Round Number", "Breakout", B5, 0.7, "Psychological level"),
    ("Super Signal", "Composite", S1, 1.5, "Momentum composite"),
    ("Multi-Confirmation", "Composite", S2, 1.4, "5-signal agreement"),
    ("Alpha Momentum", "Alpha", AB1, 1.8, "Positive alpha + 12-month momentum"),
    ("Alpha Quality", "Alpha", AB2, 1.9, "Alpha + Sharpe + ROE quality gate"),
    ("Alpha Consistency", "Alpha", AB3, 1.7, "Information ratio + drawdown control"),
    ("Alpha Asymmetric", "Alpha", AB4, 1.8, "Alpha + up/down capture asymmetry"),
    ("Risk-Adjusted Alpha", "Alpha", AB5, 1.8, "Alpha + Sortino ratio"),
    ("Low Beta Defensive", "Beta", AB6, 1.6, "Beta < 0.7 with non-negative alpha"),
    ("Beta Sweet Spot", "Beta", AB7, 1.7, "Beta 0.8-1.2 + positive alpha"),
    ("High Beta Bullish", "Beta", AB8, 1.5, "Beta > 1.2 + positive alpha"),
    ("Treynor Ratio", "Beta", AB9, 1.6, "Excess return per unit of beta"),
    ("Beta-Alpha Diverge", "Beta", AB10, 1.7, "Detects high beta with negative alpha"),
    ("Graham Defensive", "Guru", GR1, 1.8, "PE≤15, PB≤1.5, CR≥2, D/E≤0.5"),
    ("Schloss Net-Net", "Guru", SC1, 2.0, "Price below net current asset value"),
    ("Templeton Maximum Pessimism", "Guru", TP1, 1.9, "Buy at >30-40% drawdown with low PE"),
    ("Klarman Margin of Safety", "Guru", KL1, 1.9, "FCF yield + low debt + below book"),
    ("Buffett Quality", "Guru", BF1, 2.0, "ROE + FCF + low debt + earnings"),
    ("Quality Compounder", "Guru", QC1, 1.6, "ROCE + low leverage"),
    ("Greenblatt Magic Formula", "Guru", GB1, 1.8, "Earnings yield + ROIC"),
    ("Lynch GARP", "Guru", PL1, 1.7, "PEG ≤ 1 + growth + low debt"),
    ("Marks Distressed", "Guru", MK1, 1.8, "Deep value near 52W low"),
    ("Burry Contrarian", "Guru", BU1, 1.7, "Deep value PE<10, high FCF yield"),
    ("Einhorn Forensic", "Guru", EH1, 1.6, "Quality checks + red-flag screen"),
    ("Whitman Asset-Backed", "Guru", WH1, 1.7, "Below book value, asset-rich"),
    ("Low Volatility Factor", "Guru", LV1, 1.5, "Low realised vol defensive"),
    ("Value Factor (HML)", "Guru", VF1, 1.5, "High book-to-market / low PE-PB-PS"),
    ("Momentum Risk-Controlled", "Guru", MM1, 1.5, "12M momentum with Sharpe filter"),
    ("AQR Multi-Factor", "Guru", AQ1, 1.9, "Value+Momentum+Quality+LowVol"),
    ("Taleb Barbell", "Guru", TB1, 1.6, "Positive skew asymmetry"),
    ("Dalio All-Weather", "Guru", AW1, 1.5, "Low vol + low DD + positive return"),
    ("Crisis Alpha", "Guru", CA1, 1.5, "Resilience in worst 10% days"),
    ("Klarman Cash Discipline", "Guru", KC1, 1.6, "Cash fortress: CR+QR+low debt+FCF"),
    ("Munger Quality Fair Price", "Guru", MG1, 1.7, "ROE+low debt+margin+fair PE"),
    ("Fisher Growth Quality", "Guru", FI1, 1.6, "EPS/Rev growth + margin + PE gate"),
]

STRAT = {}
for name, cat, fn, w, desc in STRAT_LIBRARY:
    STRAT[name] = {"f": fn, "cat": cat, "w": w, "h": cat, "desc": desc,
                    "c": cat.lower().replace(" ", "")}

def inject_fundamentals(df, fund):
    """Inject scalar fundamentals onto every row of *df* so Guru strategies
    can read them via ``df.iloc[-1].get("PE")`` etc.

    Required keys for the 22 Guru frameworks (when available from yfinance):
      PE, PB, PS, ROE, ROCE, DebtEquity, CurrentRatio, MarketCap,
      FreeCashFlow, EPSGrowth, BookValue, Volatility, Momentum12M,
      plus optional: TrailingEPS, FCF_Yield, EarningsYield, InterestCoverage,
      CurrentAssets, TotalLiabilities, QuickRatio, RevenueGrowth, OperatingMargin.

    Returns a *copy* of df with columns added (original is not mutated).
    """
    if df is None or (hasattr(df, "empty") and df.empty):
        return df
    out = df.copy()
    if not fund:
        return out
    for k, v in fund.items():
        if v is None:
            continue
        try:
            if isinstance(v, float) and pd.isna(v):
                continue
        except Exception:
            pass
        out[k] = v
    return out


def run_all(df, include_guru=True, include_alpha_beta=True, fund=None):
    """Run all 89 strategies. Flags allow skipping Guru / Alpha-Beta tiers.

    If *fund* is provided (dict from ``fetch_fundamentals``), scalars are
    injected onto *df* before any strategy runs — this is the Guru layer
    contract. Callers that already injected may pass fund=None.
    """
    if fund:
        df = inject_fundamentals(df, fund)
    o = {}
    for name, m in STRAT.items():
        if not include_guru and m["cat"] == "Guru": continue
        if not include_alpha_beta and m["cat"] in ("Alpha", "Beta"): continue
        try:
            sg, rs = m["f"](df)
            o[name] = {"signal": sg, "reason": rs, "horizon": m["h"],
                        "weight": m["w"], "chart": m["c"], "cat": m["cat"]}
        except Exception as e:
            logging.warning(f"strategy {name}: {e}")
            o[name] = {"signal": "HOLD", "reason": "Error", "horizon": m["h"],
                        "weight": m["w"], "chart": m["c"], "cat": m["cat"]}
    return o

# ── REAL-VALUE FIX: cons() excludes n/a / Error signals from denominator ──
def cons(res, ma=3):
    """
    Weighted consensus. Strategies whose reason is a placeholder (n/a, Error,
    Need 200 SMA, etc.) are EXCLUDED from the denominator — this prevents
    missing-data HOLDs from diluting net toward zero (audit issue #4/#5).
    """
    bs = ss = hs = 0.0; nb = ns = nh = 0
    for r in res.values():
        if _is_na_sig(r.get("reason")):
            continue  # skip placeholder
        w = r["weight"]
        if r["signal"] == "BUY": bs += w; nb += 1
        elif r["signal"] == "SELL": ss += w; ns += 1
        else: hs += w; nh += 1
    t = bs + ss + hs
    if t <= 0:
        return "HOLD", 0, 0, 0, 0.0, 0.0, 0.0
    bp, sp = bs / t * 100, ss / t * 100
    net = (bs - ss) / t * 100
    if nb >= ma and bs > ss and bs > hs:
        return ("STRONG BUY" if nb >= ma + 2 or bp >= 55 else "BUY"), nb, ns, nh, bp, sp, net
    if ns >= ma and ss > bs and ss > hs:
        return ("STRONG SELL" if ns >= ma + 2 or sp >= 55 else "SELL"), nb, ns, nh, bp, sp, net
    return "HOLD", nb, ns, nh, bp, sp, net

# end of part 2
# ═══ FUNDAMENTALS (speed-optimized) ═══
def _info_with_retry(ticker, retries=2):
    """Fetch yf.Ticker(ticker).info with retries on transient failures."""
    for attempt in range(retries + 1):
        try:
            info = yf.Ticker(ticker).info or {}
            if info: return info
        except Exception as e:
            if attempt < retries:
                _time.sleep(0.5 * (attempt + 1))
            else:
                logging.warning(f"_info_with_retry {ticker}: {e}")
    return {}

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_fundamentals_core(ticker):
    """Core fundamentals — info + financials + balance_sheet (+ cashflow if needed).
    NO price download. Momentum12M/Volatility added by fetch_fundamentals."""
    out = {}
    try:
        info = _info_with_retry(ticker)
        if not info: return {}

        out["PE"] = info.get("trailingPE")
        out["ForwardPE"] = info.get("forwardPE")
        out["PEG"] = info.get("pegRatio") or info.get("trailingPegRatio")
        out["PB"] = info.get("priceToBook")
        out["PS"] = info.get("priceToSalesTrailing12Months")
        out["EV_EBITDA"] = info.get("enterpriseToEbitda")
        out["EV_Sales"] = info.get("enterpriseToRevenue")
        out["EnterpriseValue"] = info.get("enterpriseValue")
        out["MarketCap"] = info.get("marketCap")
        out["BookValue"] = info.get("bookValue")
        out["TrailingEPS"] = info.get("trailingEps")
        out["ForwardEPS"] = info.get("forwardEps")
        roe = info.get("returnOnEquity"); out["ROE"] = (roe * 100) if roe is not None else None
        roa = info.get("returnOnAssets"); out["ROA"] = (roa * 100) if roa is not None else None
        gm = info.get("grossMargins"); out["GrossMargin"] = (gm * 100) if gm is not None else None
        om = info.get("operatingMargins"); out["OperatingMargin"] = (om * 100) if om is not None else None
        nm = info.get("profitMargins"); out["NetMargin"] = (nm * 100) if nm is not None else None
        out["ROCE"] = None; out["ReturnOnCapital"] = None; out["EarningsYield"] = None
        eg = info.get("earningsGrowth"); out["EPSGrowth"] = (eg * 100) if eg is not None else None
        rg = info.get("revenueGrowth"); out["RevenueGrowth"] = (rg * 100) if rg is not None else None
        eqg = info.get("earningsQuarterlyGrowth")
        out["EPSGrowthQ"] = (eqg * 100) if eqg is not None else None
        de = info.get("debtToEquity")
        if de is not None:
            try:
                de = float(de)
                if de > 10: de = de / 100
            except Exception: pass
        out["DebtEquity"] = de
        out["CurrentRatio"] = info.get("currentRatio")
        out["QuickRatio"] = info.get("quickRatio")
        out["InterestCoverage"] = None
        out["TotalCash"] = info.get("totalCash")
        out["TotalDebt"] = info.get("totalDebt")
        out["NetDebt"] = None
        if out.get("TotalDebt") is not None and out.get("TotalCash") is not None:
            try: out["NetDebt"] = float(out["TotalDebt"]) - float(out["TotalCash"])
            except Exception: pass
        out["FreeCashFlow"] = info.get("freeCashflow")
        out["OperatingCashFlow"] = info.get("operatingCashflow")
        out["FCF_Yield"] = None
        out["DividendYield"] = info.get("dividendYield")
        if out["DividendYield"] is not None and out["DividendYield"] < 1:
            out["DividendYield"] = out["DividendYield"] * 100
        out["Beta"] = info.get("beta")
        out["SharesOutstanding"] = info.get("sharesOutstanding")
        out["FloatShares"] = info.get("floatShares")
        out["HeldPercentInsiders"] = info.get("heldPercentInsiders")
        out["HeldPercentInstitutions"] = info.get("heldPercentInstitutions")
        out["ShortRatio"] = info.get("shortRatio")
        out["PayoutRatio"] = info.get("payoutRatio")
        if out["PayoutRatio"] is not None and out["PayoutRatio"] < 2:
            out["PayoutRatio"] = out["PayoutRatio"] * 100
        out["CurrentAssets"] = None; out["TotalLiabilities"] = None

        # Lazy fetches — independent try blocks (audit fix)
        fin = None; bs = None; cf = None
        try: fin = yf.Ticker(ticker).financials
        except Exception: pass
        try: bs = yf.Ticker(ticker).balance_sheet
        except Exception: pass

        if bs is not None and not bs.empty:
            try:
                for k in ["Current Assets", "CurrentAssets", "Total Current Assets"]:
                    if k in bs.index:
                        v = bs.loc[k].iloc[0]
                        if pd.notna(v): out["CurrentAssets"] = float(v); break
                for k in ["Total Liabilities Net Minority Interest", "Total Liabilities",
                          "TotalLiabilities"]:
                    if k in bs.index:
                        v = bs.loc[k].iloc[0]
                        if pd.notna(v) and "Equity" not in k:
                            out["TotalLiabilities"] = float(v); break
            except Exception: pass

        # ROCE = EBIT / (Total Assets − Current Liabilities)
        try:
            ebit = None
            if fin is not None and not fin.empty and "EBIT" in fin.index:
                ebit = float(fin.loc["EBIT"].iloc[0])
            if ebit and bs is not None and not bs.empty:
                ta = float(bs.loc["Total Assets"].iloc[0]) if "Total Assets" in bs.index else None
                cl = float(bs.loc["Current Liabilities"].iloc[0]) if "Current Liabilities" in bs.index else None
                if ta and cl and (ta - cl) != 0: out["ROCE"] = (ebit / (ta - cl)) * 100
        except Exception: pass

        # Earnings Yield = EBIT / EV
        try:
            mc = out.get("MarketCap"); ebit = None
            if fin is not None and not fin.empty and "EBIT" in fin.index:
                ebit = float(fin.loc["EBIT"].iloc[0])
            if ebit and mc:
                ev = mc
                if bs is not None and not bs.empty:
                    debt = float(bs.loc["Total Debt"].iloc[0]) if "Total Debt" in bs.index else 0
                    cash = float(bs.loc["Cash And Cash Equivalents"].iloc[0]) if "Cash And Cash Equivalents" in bs.index else 0
                    ev = mc + (debt or 0) - (cash or 0)
                if ev and ev > 0: out["EarningsYield"] = ebit / ev
        except Exception: pass

        # Return on Capital = EBIT / (NWC + Net PPE)
        try:
            ebit = None
            if fin is not None and not fin.empty and "EBIT" in fin.index:
                ebit = float(fin.loc["EBIT"].iloc[0])
            if ebit and bs is not None and not bs.empty:
                ca = float(bs.loc["Current Assets"].iloc[0]) if "Current Assets" in bs.index else 0
                cl = float(bs.loc["Current Liabilities"].iloc[0]) if "Current Liabilities" in bs.index else 0
                nwc = (ca or 0) - (cl or 0)
                nfa = float(bs.loc["Net PPE"].iloc[0]) if "Net PPE" in bs.index else 0
                denom = nwc + (nfa or 0)
                if denom and denom != 0: out["ReturnOnCapital"] = ebit / denom
        except Exception: pass

        # FCF — lazy cashflow fetch only if info lacked it
        if out.get("FreeCashFlow") is None:
            try:
                cf = yf.Ticker(ticker).cashflow
                if cf is not None and not cf.empty:
                    ocf = cf.loc["Operating Cash Flow"].iloc[0] if "Operating Cash Flow" in cf.index else None
                    capex = cf.loc["Capital Expenditure"].iloc[0] if "Capital Expenditure" in cf.index else 0
                    if ocf: out["FreeCashFlow"] = float(ocf) + float(capex or 0)
            except Exception: pass

        if out.get("FCF_Yield") is None and out.get("FreeCashFlow") and out.get("MarketCap"):
            try:
                mc = float(out["MarketCap"])
                if mc > 0: out["FCF_Yield"] = out["FreeCashFlow"] / mc * 100
            except Exception: pass

        # Interest coverage
        try:
            if fin is not None and not fin.empty and "EBIT" in fin.index and "Interest Expense" in fin.index:
                ebit = float(fin.loc["EBIT"].iloc[0])
                interest = abs(float(fin.loc["Interest Expense"].iloc[0]))
                if interest > 0: out["InterestCoverage"] = ebit / interest
        except Exception: pass

        return out
    except Exception as e:
        logging.warning(f"_fetch_fundamentals_core {ticker}: {e}")
        return out

def fetch_fundamentals(ticker, price_df=None):
    """
    Full fundamentals. If price_df is passed, computes Momentum12M/Volatility
    from it and skips the internal 1y download — saves 1 network call/ticker.
    """
    out = _fetch_fundamentals_core(ticker)
    if not out: return {}
    closes = None
    if price_df is not None and not price_df.empty and "Close" in price_df.columns:
        closes = price_df["Close"].dropna()
    if closes is not None:
        try:
            if len(closes) >= 200:
                out["Momentum12M"] = (float(closes.iloc[-1]) / float(closes.iloc[-200]) - 1) * 100
            if len(closes) >= 60:
                out["Volatility"] = float(closes.pct_change().dropna().std() * np.sqrt(252) * 100)
        except Exception: pass
    else:
        try:
            hist = yf.download(ticker, period="1y", progress=False, auto_adjust=True)
            if hist is not None and not hist.empty:
                if isinstance(hist.columns, pd.MultiIndex):
                    hist.columns = hist.columns.get_level_values(0)
                closes = hist["Close"].dropna()
                if len(closes) >= 200:
                    out["Momentum12M"] = (float(closes.iloc[-1]) / float(closes.iloc[-200]) - 1) * 100
                if len(closes) >= 60:
                    out["Volatility"] = float(closes.pct_change().dropna().std() * np.sqrt(252) * 100)
        except Exception: pass
    return out


def load_fundamentals(tkr):
    """Alias for fetch_fundamentals — kept for call-site compatibility."""
    return fetch_fundamentals(tkr) or None

# ═══ FINANCIAL SCORE — with coverage gate (FIX #3) ═══
# Total nominal weight sum = 13.0 (ROE 2 + ROCE 2 + D/E 1.5 + CR 1 + IC 1 + EPSG 1.5
#                               + RevG 1 + FCF 1.5 + PE 1 + OPM 1)
_FIN_TOTAL_WEIGHT = 13.0
_FIN_MIN_WEIGHT = 4.0          # absolute — at least ~4 checks must be present
_FIN_MIN_COVERAGE = 0.35       # relative — 35% of total weight

def _financial_score(fund):
    """
    Weighted 0–10 financial health score with a COVERAGE GATE.
    - Requires min weight (4.0) and min coverage (35%) of checks to be present.
    - Shrinks the score toward neutral 5.0 by coverage factor (like mscore).
    - Returns (score, label). Prevents 1-check "ROE only" → Fin = 10.0.
    """
    if not fund: return 5.0, "No Data"
    score = 0.0; total = 0.0
    def chk(key, condition, weight=1.0):
        nonlocal score, total
        v = fund.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            total += weight
            try:
                if condition(v): score += weight
            except Exception: pass
    chk("ROE", lambda v: v >= 15, 2.0)
    chk("ROCE", lambda v: v >= 15, 2.0)
    chk("DebtEquity", lambda v: v <= 1.0, 1.5)
    chk("CurrentRatio", lambda v: v >= 1.5, 1.0)
    chk("InterestCoverage", lambda v: v >= 3, 1.0)
    chk("EPSGrowth", lambda v: v >= 10, 1.5)
    chk("RevenueGrowth", lambda v: v >= 10, 1.0)
    chk("FreeCashFlow", lambda v: v > 0, 1.5)
    chk("PE", lambda v: 0 < v < 40, 1.0)
    chk("OperatingMargin", lambda v: v >= 15, 1.0)

    if total < _FIN_MIN_WEIGHT:
        return 5.0, "Low coverage"
    coverage = total / _FIN_TOTAL_WEIGHT
    if coverage < _FIN_MIN_COVERAGE:
        return 5.0, "Low coverage"

    raw_sc = (score / total) * 10.0  # 0–10 on present checks only
    # Shrink toward neutral 5.0 when coverage < 75%
    conf = min(1.0, coverage / 0.75)
    sc = 5.0 + (raw_sc - 5.0) * conf
    sc = round(sc, 2)

    if sc >= 8: lbl = "Excellent"
    elif sc >= 6.5: lbl = "Strong"
    elif sc >= 4: lbl = "Average"
    elif sc >= 2.5: lbl = "Weak"
    else: lbl = "Poor"
    return sc, lbl

# ═══ SHORT-TERM ALPHA SCORE (with "No Data" on all-NaN — FIX #8) ═══
def _alpha_score(df):
    """
    Short-term momentum alpha. Returns (5.0, "No Data") if all inputs are
    NaN — prevents fake-neutral score from entering period consensus.
    """
    try:
        l = df.iloc[-1]; score = 5.0
        n_valid = 0
        adx = l.get("ADX", 20); vr = l.get("VolRatio", 1.0)
        rsi_v = l.get("RSI14", 50); st_dir = l.get("ST_Dir", 0)
        if pd.notna(adx):
            n_valid += 1
            if adx > 25: score += 1.5
        if pd.notna(vr):
            n_valid += 1
            if vr > 1.5: score += 1.0
        if pd.notna(st_dir):
            n_valid += 1
            if st_dir == 1: score += 1.0
        if pd.notna(rsi_v):
            n_valid += 1
            if rsi_v < 30: score += 1.0
            elif rsi_v > 70: score -= 0.5
        ce_dir = l.get("CE_Dir")
        if pd.notna(ce_dir):
            n_valid += 1
            if ce_dir == 1: score += 0.5
        if n_valid == 0:
            return 5.0, "No Data"
        score = max(0, min(10, score))
        lbl = "Bullish" if score >= 6.5 else ("Bearish" if score <= 3.5 else "Neutral")
        return score, lbl
    except Exception:
        return 5.0, "No Data"

# ═══ PERIOD CONSENSUS (uses fixed n/a-excluding votes) ═══
def compute_period_consensus(df_raw, fundamentals, period_key):
    """Recompute all 89 strategies on a fresh slice for the given period."""
    cfg = PERIODS[period_key]
    lb = cfg["lookback"]
    min_bars = cfg.get("min_bars", 20)
    raw_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df_raw.columns]
    raw_slice = df_raw[raw_cols].tail(lb).copy()
    if len(raw_slice) < min_bars: return None
    try:
        dfi = add_ind(raw_slice)
        df_slice = add_master(dfi)
    except Exception as e:
        logging.warning(f"compute_period_consensus add_ind {period_key}: {e}")
        return None
    all_res = run_all(df_slice, include_guru=True, include_alpha_beta=True,
                      fund=fundamentals)
    guru_sigs = [r["signal"] for n, r in all_res.items()
                  if r["cat"] == "Guru" and not _is_na_sig(r.get("reason"))]
    if guru_sigs and all(s == "HOLD" for s in guru_sigs):
        all_res = {n: r for n, r in all_res.items() if r["cat"] != "Guru"}

    # ── Real-value vote tally — excludes n/a / Error placeholders ──
    bs = ss = hs = 0.0; nb = ns = nh = 0
    for r in all_res.values():
        if _is_na_sig(r.get("reason")): continue
        w = r["weight"]
        if r["signal"] == "BUY": bs += w; nb += 1
        elif r["signal"] == "SELL": ss += w; ns += 1
        else: hs += w; nh += 1
    total = bs + ss + hs
    if total > 0:
        bp = bs / total * 100; sp = ss / total * 100
        net = (bs - ss) / total * 100
    else:
        bp = sp = net = 0.0

    try: tech_score, tech_label, _ = mscore(df_slice)
    except Exception: tech_score, tech_label = 5.0, "No Data"
    fin_score, fin_label = _financial_score(fundamentals)
    try: alpha_score, alpha_label = _alpha_score(df_slice)
    except Exception: alpha_score, alpha_label = 5.0, "No Data"

    # Composite uses only valid components
    weights = {"tech": 0.35, "fin": 0.30, "alpha": 0.20, "net": 0.15}
    if tech_label in ("No Data", "Insufficient"): weights["tech"] = 0
    if fin_label == "Low coverage": weights["fin"] = 0
    if alpha_label == "No Data": weights["alpha"] = 0
    wsum = sum(weights.values())
    if wsum <= 0:
        composite = 5.0
    else:
        composite = (
            tech_score * weights["tech"] +
            fin_score * weights["fin"] +
            alpha_score * weights["alpha"] +
            (net + 100) / 20 * weights["net"]
        ) / wsum

    if composite >= 8.0: overall = "STRONG BUY"
    elif composite >= 6.5: overall = "BUY"
    elif composite >= 4.0: overall = "HOLD"
    elif composite >= 2.5: overall = "SELL"
    else: overall = "STRONG SELL"
    return {"period": period_key, "label": cfg["label"], "overall": overall,
            "composite": round(composite, 2),
            "tech_score": round(tech_score, 2), "tech_label": tech_label,
            "fin_score": round(fin_score, 2), "fin_label": fin_label,
            "alpha_score": round(alpha_score, 2), "alpha_label": alpha_label,
            "buy_votes": nb, "sell_votes": ns, "hold_votes": nh,
            "buy_pct": round(bp, 1), "sell_pct": round(sp, 1), "net": round(net, 1),
            "total_strategies": len(all_res), "bars_used": len(raw_slice)}

@st.cache_data(ttl=600, show_spinner=False)
def compute_all_period_consensus(ticker, period="2y"):
    try:
        raw, resolved = load_yf(ticker, period)
        if raw is None or len(raw) < 30: return None
        raw_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
        raw = raw[raw_cols].copy()
        fund = fetch_fundamentals(resolved, price_df=raw)
        out = {}
        for pk in PERIODS:
            c = compute_period_consensus(raw, fund, pk)
            if c: out[pk] = c
        return out
    except Exception as e:
        logging.warning(f"compute_all_period_consensus {ticker}: {e}")
        return None

# ═══ STAGE 1: FAST TECHNICAL SCANNER (with n/a exclusion) ═══
@st.cache_data(ttl=1800, show_spinner=False)
def _fast_scan_batch(batch_tickers, batch_id=0):
    """
    Scan a batch using ONE multi-ticker yf.download.
    Weighted period average. n/a/Error strategies EXCLUDED from net calc.
    """
    results = []
    try:
        data = yf.download(list(batch_tickers), period="2y", interval="1d",
                            group_by="ticker", auto_adjust=True,
                            threads=True, progress=False)
        if data is None or data.empty: return results
    except Exception as e:
        logging.warning(f"batch {batch_id} download: {e}")
        return results
    multi = isinstance(data.columns, pd.MultiIndex)
    if not multi and len(batch_tickers) != 1:
        return results
    for tkr in batch_tickers:
        try:
            if multi:
                if tkr not in data.columns.get_level_values(0): continue
                raw = data[tkr].dropna(subset=["Close"])
            else:
                raw = data.dropna(subset=["Close"])
            if raw is None or len(raw) < 30: continue
            raw_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
            raw = raw[raw_cols].copy()
            period_scores = {}
            for pk, pcfg in PERIODS.items():
                lb = pcfg["lookback"]; mb = pcfg.get("min_bars", 20)
                slc = raw.tail(lb).copy()
                if len(slc) < mb: continue
                try:
                    dfi = add_ind(slc)
                    df_slice = add_master(dfi)
                except Exception as e:
                    logging.warning(f"fast_scan add_ind {tkr} {pk}: {e}")
                    continue
                try: ts, _, _ = mscore(df_slice)
                except Exception: ts = 5.0
                try: als, _ = _alpha_score(df_slice)
                except Exception: als = 5.0
                res_slice = run_all(df_slice, include_guru=False, include_alpha_beta=False)
                # ── n/a exclusion ──
                bs = ss = hs = 0.0
                for r in res_slice.values():
                    if _is_na_sig(r.get("reason")): continue
                    w = r["weight"]
                    if r["signal"] == "BUY": bs += w
                    elif r["signal"] == "SELL": ss += w
                    else: hs += w
                tot = bs + ss + hs
                net = (bs - ss) / tot * 100 if tot > 0 else 0.0
                comp = ts * 0.45 + als * 0.30 + (net + 100) / 20 * 0.25
                period_scores[pk] = round(comp, 2)
            if not period_scores: continue
            weighted_sum = 0.0; weight_total = 0.0
            for pk, sc in period_scores.items():
                w = PERIODS[pk]["weight"]
                weighted_sum += sc * w
                weight_total += w
            weighted_tech = weighted_sum / weight_total if weight_total > 0 else 0.0
            results.append({
                "YFTicker": tkr, "Close": round(float(raw["Close"].iloc[-1]), 2),
                "MTech": round(weighted_tech, 2),
                "P1D": period_scores.get("1D", 0.0),
                "P1M": period_scores.get("1M", 0.0),
                "P3M": period_scores.get("3M", 0.0),
                "P6M": period_scores.get("6M", 0.0),
                "P1Y": period_scores.get("1Y", 0.0),
            })
        except Exception as e:
            logging.warning(f"fast_scan {tkr}: {e}")
            continue
    return results

def fast_scan_universe(tickers, min_mtech=6.0, min_1y=5.5, min_6m=5.5,
                        progress_cb=None, batch_size=150, max_workers=8):
    """STAGE 1 — Technical only, parallel. batch_size=150, workers=8."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    batches = [tickers[i:i + batch_size] for i in range(0, len(tickers), batch_size)]
    all_rows = []; done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_fast_scan_batch, b, i): i for i, b in enumerate(batches)}
        for fut in as_completed(futures):
            try: all_rows.extend(fut.result())
            except Exception as e:
                logging.warning(f"fast_scan future: {e}")
            done += 1
            if progress_cb: progress_cb(done, len(batches))
    if not all_rows: return pd.DataFrame()
    out = pd.DataFrame(all_rows)
    out = out[(out["MTech"] >= min_mtech) &
              (out["P1Y"] >= min_1y) &
              (out["P6M"] >= min_6m)]
    out = out.sort_values(["MTech", "P1Y"], ascending=False).reset_index(drop=True)
    return out

# ═══ STAGE 2: DEEP SCAN — valid-only Guru Net + R² + N Obs ═══
@st.cache_data(ttl=1800, show_spinner=False)
def _deep_scan_one(ticker):
    """
    Full analysis — fundamentals + gurus + alpha/beta + final composite.

    SPEED FIXES:
      - fetch_fundamentals(resolved, price_df=raw) → skips redundant 1y download
      - run_all(..., include_alpha_beta=False) → skips 10 wasted AB re-runs
        (uses `ab` directly for alpha_score)

    REAL-VALUE FIXES:
      - Guru Net excludes n/a gurus from denominator
      - Guru column = integer counts of VALID gurus (not weighted sums)
      - Returns R² and N Obs for industry alpha gate
    """
    try:
        raw, resolved = load_yf(ticker, "2y")
        if raw is None or len(raw) < 30: return None
        raw_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
        raw = raw[raw_cols].copy()
        df_1y = raw.tail(252).copy()
        dfi = add_ind(df_1y)
        df = add_master(dfi)

        # Speed fix #1: pass price_df=raw → skip redundant download
        fund = fetch_fundamentals(resolved, price_df=raw)
        # Inject via helper so Guru strategies see PE/PB/ROE/... on df.iloc[-1]
        df = inject_fundamentals(df, fund)

        ab = compute_alpha_beta(raw)

        # Speed fix #2: skip AB1–AB10 re-run (they call _ab which recomputes)
        # fund already injected above; pass fund=None to avoid double-copy
        res = run_all(df, include_guru=True, include_alpha_beta=False, fund=None)

        # ── Real-value Guru Net: exclude n/a gurus from denominator ──
        guru_buy_w = guru_sell_w = guru_hold_w = 0.0
        guru_buy_n = guru_sell_n = guru_hold_n = 0
        for name, r in res.items():
            if r["cat"] != "Guru": continue
            if _is_na_sig(r.get("reason")): continue  # skip placeholder
            w = r["weight"]; sig = r["signal"]
            if sig == "BUY": guru_buy_w += w; guru_buy_n += 1
            elif sig == "SELL": guru_sell_w += w; guru_sell_n += 1
            else: guru_hold_w += w; guru_hold_n += 1

        guru_total_w = guru_buy_w + guru_sell_w + guru_hold_w
        if guru_total_w > 0:
            guru_net = (guru_buy_w - guru_sell_w) / guru_total_w * 100
            guru_score = (guru_net + 100) / 20
        else:
            guru_net = None          # no valid gurus at all
            guru_score = 5.0

        fin_score, fin_label = _financial_score(fund)
        if fin_label == "Low coverage":
            fin_for_composite = 5.0
        else:
            fin_for_composite = fin_score

        if ab and ab.get("alpha") is not None:
            alpha_s = _cl((ab["alpha"] + 10) / 20) * 10
            sharpe_s = _cl((ab["sharpe"] + 1) / 2) * 10
            alpha_score = round(0.6 * alpha_s + 0.4 * sharpe_s, 2)
        else:
            alpha_score = 5.0

        tech_score, tech_lbl, _ = mscore(df)
        if tech_lbl in ("No Data", "Insufficient"):
            tech_for_composite = 5.0
        else:
            tech_for_composite = tech_score

        # ── Composite with re-normalized weights when a component is n/a ──
        weights = {"tech": 0.35, "fin": 0.25, "guru": 0.20, "alpha": 0.20}
        if tech_lbl in ("No Data", "Insufficient"): weights["tech"] = 0
        if fin_label == "Low coverage": weights["fin"] = 0
        if guru_net is None: weights["guru"] = 0
        if ab is None or ab.get("alpha") is None: weights["alpha"] = 0
        wsum = sum(weights.values()) or 1.0
        final = round((
            tech_for_composite * weights["tech"] +
            fin_for_composite * weights["fin"] +
            guru_score * weights["guru"] +
            alpha_score * weights["alpha"]
        ) / wsum, 2)

        if final >= 7.5: signal = "STRONG BUY"
        elif final >= 6.0: signal = "BUY"
        elif final >= 4.5: signal = "HOLD"
        elif final >= 3.0: signal = "SELL"
        else: signal = "STRONG SELL"

        return {
            "YFTicker": resolved,
            "Tech 1Y": round(tech_score, 2),
            "Fin": round(fin_score, 2),
            # Guru = integer counts of VALID gurus (BUY/SELL/HOLD)
            "Guru": f"{guru_buy_n}/{guru_sell_n}/{guru_hold_n}",
            "Guru Net": round(guru_net, 1) if guru_net is not None else None,
            "Alpha %": round(ab["alpha"], 2) if ab and ab.get("alpha") is not None else None,
            "Alpha Score": round(alpha_score, 2),
            "Beta": round(ab["beta"], 2) if ab and ab.get("beta") is not None else None,
            "Sharpe": round(ab["sharpe"], 2) if ab and ab.get("sharpe") is not None else None,
            "R²": round(ab["r_squared"], 2) if ab and ab.get("r_squared") is not None else None,
            "N Obs": ab["n_obs"] if ab else None,
            "Final": final,
            "Signal": signal,
        }
    except Exception as e:
        logging.warning(f"_deep_scan_one {ticker}: {e}")
        return None

def deep_scan_candidates(candidates_df, max_n=None, progress_cb=None, workers=8):
    """
    STAGE 2 — Deep scan candidates.

    FIX: max_n=None → process ALL Stage-1 survivors (was capped at 100).
    workers=8 (was 4).

    After merge, computes Alpha Percentile ranked among the Stage-2 analyzed set
    (not the full market). This is a relative rank within the screened survivors.
    NaN alpha is pushed to the bottom (percentile ~0) so stocks without alpha
    data cannot pass the ≥80 gate by accident.
    """
    if candidates_df is None or candidates_df.empty:
        return pd.DataFrame()
    if max_n is not None and max_n > 0:
        top = candidates_df.head(max_n).copy()
    else:
        top = candidates_df.copy()

    tickers = top["YFTicker"].tolist()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    rows = []; done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_deep_scan_one, t): t for t in tickers}
        for fut in as_completed(futures):
            try:
                r = fut.result()
                if r: rows.append(r)
            except Exception as e:
                logging.warning(f"deep_scan {futures[fut]}: {e}")
            done += 1
            if progress_cb: progress_cb(done, len(tickers))
    if not rows:
        return pd.DataFrame()
    deep_df = pd.DataFrame(rows)
    merged = top.merge(deep_df, on="YFTicker", how="left")
    merged = merged.sort_values("Final", ascending=False, na_position="last").reset_index(drop=True)

    # ── Alpha Percentile ranked among Stage-2 survivors ──
    # This is a relative rank within the already-filtered set (not full-market).
    # NaN alpha → bottom of ranking (will not pass ≥80 gate).
    if "Alpha %" in merged.columns:
        merged["Alpha Percentile"] = (
            merged["Alpha %"].rank(pct=True, na_option='bottom') * 100
        ).round(1)
    else:
        merged["Alpha Percentile"] = None

    return merged

# ═══ FILTER 1 — STRICT (original) ═══
def apply_strict_filter(df, min_guru_net=20.0, min_alpha_score=8.0, min_fin=8.0,
                        signal="STRONG BUY", min_alpha_pct=None, min_final=None):
    """Filter 1 — original strict criteria: Signal + Guru + Alpha + Fin."""
    if df is None or df.empty: return pd.DataFrame()
    f = df.copy()
    if "Signal" in f.columns:
        f = f[f["Signal"] == signal]
    if "Guru Net" in f.columns:
        f = f[f["Guru Net"].notna() & (f["Guru Net"] > min_guru_net)]
    if "Alpha Score" in f.columns and min_alpha_score is not None:
        f = f[f["Alpha Score"].notna() & (f["Alpha Score"] > min_alpha_score)]
    if "Fin" in f.columns:
        f = f[f["Fin"].notna() & (f["Fin"] > min_fin)]
    if min_alpha_pct is not None and "Alpha %" in f.columns:
        f = f[f["Alpha %"].notna() & (f["Alpha %"] > min_alpha_pct)]
    if min_final is not None and "Final" in f.columns:
        f = f[f["Final"].notna() & (f["Final"] > min_final)]
    return f.reset_index(drop=True)

# ═══ FILTER 2 — INDUSTRY-GRADE ALPHA GATE ═══
def apply_filter2(df, min_tech=8.0, min_fin=8.0, min_guru=20.0, min_beta=1.0,
                   min_alpha_pct=5.0, min_alpha_pctile=80.0, min_r2=0.4):
    """
    Filter 2 — quality + alpha gate:

      Tech 1Y > min_tech          (full 59-strategy score on 1Y slice)
      Fin > min_fin               (financial health 0–10)
      Guru Net > min_guru         (net guru bullishness)
      Beta ≥ min_beta             (blocks low-beta defensive names)
      Alpha % > min_alpha_pct     (raw annualized Jensen alpha — exceptional band >5%)
      Alpha Percentile ≥ min_alpha_pctile  (rank among Stage-2 survivors; ≥80 ≈ top quintile of the screened set)
      R² ≥ min_r2                 (noise gate — low-R² alpha is statistical noise)

    Note: Alpha Percentile is relative to the Stage-2 analyzed universe, not the
    entire market. Use it together with the absolute Alpha % threshold.
    """
    if df is None or df.empty: return pd.DataFrame()
    f = df.copy()
    if "Tech 1Y" in f.columns:
        f = f[f["Tech 1Y"].notna() & (f["Tech 1Y"] > min_tech)]
    if "Fin" in f.columns:
        f = f[f["Fin"].notna() & (f["Fin"] > min_fin)]
    if "Guru Net" in f.columns:
        f = f[f["Guru Net"].notna() & (f["Guru Net"] > min_guru)]
    if "Beta" in f.columns:
        f = f[f["Beta"].notna() & (f["Beta"] >= min_beta)]
    if "Alpha %" in f.columns:
        f = f[f["Alpha %"].notna() & (f["Alpha %"] > min_alpha_pct)]
    if "Alpha Percentile" in f.columns:
        f = f[f["Alpha Percentile"].notna() & (f["Alpha Percentile"] >= min_alpha_pctile)]
    if "R²" in f.columns:
        f = f[f["R²"].notna() & (f["R²"] >= min_r2)]
    return f.reset_index(drop=True)

# ═══ UTILITIES ═══
def estimate_scan_time(n_tickers, batch_size=150, workers=8, sec_per_batch=45):
    """Rough estimate (seconds) for stage-1 scan."""
    batches = (n_tickers + batch_size - 1) // batch_size
    return round(batches * sec_per_batch / max(1, workers))

@st.cache_data(ttl=300, show_spinner=False)
def get_mcap(t):
    try:
        mc = (yf.Ticker(t).info or {}).get("marketCap")
        if mc: return float(mc) / 1e7
    except Exception: pass
    return None

def sig_date(df, thr=7.0, lb=90):
    n = min(lb, len(df))
    if n < 30: return None, None
    sc = []; idx = df.index[len(df) - n:]
    for i in range(len(df) - n, len(df)):
        sub = df.iloc[:i + 1]
        if len(sub) < 30: sc.append(np.nan); continue
        try: s, _, _ = mscore(sub); sc.append(s)
        except Exception: sc.append(np.nan)
    ser = pd.Series(sc, index=idx).dropna()
    if ser.empty: return None, None
    ab = ser >= thr; cu = ab & (~ab.shift(1).fillna(False)); h = ser.index[cu]
    if len(h) > 0: sd = h[-1]
    elif ab.any(): sd = ser.index[ab][-1]
    else: sd = ser.index[0]
    return sd, float(df.loc[sd, "Close"])

@st.cache_data(ttl=600, show_spinner=False)
def scan_uni(tks, period="1y", minscore=6.0):
    rows = []
    for t in tks:
        try:
            raw, res = load_yf(t, _py(period))
            if raw is None or len(raw) < 60: continue
            dfi = add_ind(raw); sc, lb, _ = mscore(dfi)
            if lb in ("No Data", "Insufficient"): continue
            if sc < minscore: continue
            lc = float(dfi["Close"].iloc[-1]); sd, sp = sig_date(dfi, 7.0, 90)
            if sd is None or not sp or sp <= 0: continue
            rows.append({"Ticker": res.replace(".NS", "").replace(".BO", ""), "YFTicker": res,
                          "Close Price": round(lc, 2), "Indicator Score": round(sc, 3),
                          "Market Cap (Cr)": round(get_mcap(res), 2) if get_mcap(res) else None,
                          "Sentiment": lb, "Signal Date": sd.strftime("%d/%m/%Y"),
                          "Price at Signal": round(sp, 2),
                          "Days Since Signal": int(len(dfi.loc[sd:]) - 1),
                          "Price Change %": round((lc / sp - 1) * 100, 2)})
        except Exception as e:
            logging.warning(f"scan_uni {t}: {e}")
            continue
    o = pd.DataFrame(rows)
    if not o.empty: o = o.sort_values("Indicator Score", ascending=False).reset_index(drop=True)
    return o

# ═══ NIFTY 100 BASELINE LIST ═══
N100 = ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS","HINDUNILVR.NS","ITC.NS",
        "SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS","LT.NS","AXISBANK.NS","BAJFINANCE.NS",
        "ASIANPAINT.NS","MARUTI.NS","SUNPHARMA.NS","TITAN.NS","WIPRO.NS","ULTRACEMCO.NS",
        "NESTLEIND.NS","POWERGRID.NS","NTPC.NS","HCLTECH.NS","M&M.NS","TATAMOTORS.NS",
        "ADANIENT.NS","JSWSTEEL.NS","TATASTEEL.NS","INDUSINDBK.NS","TECHM.NS","BAJAJFINSV.NS",
        "ONGC.NS","HDFCLIFE.NS","CIPLA.NS","DRREDDY.NS","DIVISLAB.NS","BRITANNIA.NS",
        "EICHERMOT.NS","APOLLOHOSP.NS","COALINDIA.NS","BPCL.NS","HEROMOTOCO.NS","GRASIM.NS",
        "SBILIFE.NS","ADANIPORTS.NS","TATACONSUM.NS","PIDILITIND.NS","DABUR.NS","HAVELLS.NS",
        "SIEMENS.NS","BEL.NS","IOC.NS","VEDL.NS","HINDALCO.NS","DLF.NS","GODREJCP.NS",
        "ICICIPRULI.NS","SHREECEM.NS","AMBUJACEM.NS","BANKBARODA.NS","PNB.NS","CANBK.NS",
        "IDFCFIRSTB.NS","FEDERALBNK.NS","AUBANK.NS","IRCTC.NS","ZOMATO.NS","PAYTM.NS","NYKAA.NS",
        "POLICYBZR.NS","PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","LTIM.NS","PAGEIND.NS",
        "VOLTAS.NS","CROMPTON.NS","POLYCAB.NS","DIXON.NS","TRENT.NS","BIOCON.NS","LUPIN.NS",
        "AUROPHARMA.NS","TORNTPHARM.NS","ALKEM.NS","INDIGO.NS","JUBLFOOD.NS","DMART.NS",
        "BERGEPAINT.NS","COLPAL.NS","MARICO.NS","UBL.NS","RADICO.NS","VBL.NS","MRF.NS",
        "APOLLOTYRE.NS","BOSCHLTD.NS","MOTHERSON.NS","TIINDIA.NS","SONACOMS.NS","UNOMINDA.NS"]

# end of part 3
# ═══ NaN-safe number helper ═══
def _safe_num(v, fmt=".1f", default="—"):
    if v is None: return default
    try:
        if isinstance(v, float) and pd.isna(v): return default
        return format(float(v), fmt)
    except Exception: return default

# ═══ UPDATED sc_master — real-value audit #7 ═══
# Replaces Part-1 version. NaN indicators marked "n/a" (not fake 5.0).
def sc_master(df):
    """
    Indicator breakdown table for the Master Chart.
    NaN indicators are marked 'n/a' with Score=NaN — excluded from weighted
    average. Overall score = Σ(valid Score × Weight) / Σ(valid Weight).
    """
    l = df.iloc[-1]; rows = []
    def add(n, s, w):
        try:
            if s is None or (isinstance(s, float) and pd.isna(s)):
                add_na(n, w)
                return
            s = round(max(0.0, min(10.0, float(s))), 1)
        except Exception:
            add_na(n, w)
            return
        rows.append({"Indicator": n,
                      "State": "Bullish" if s >= 6 else ("Bearish" if s <= 4 else "Neutral"),
                      "Score": s, "Weight": w})
    def add_na(n, w):
        rows.append({"Indicator": n, "State": "n/a",
                      "Score": float("nan"), "Weight": w})

    c = float(l["Close"]) if pd.notna(l.get("Close")) else 1.0

    # MACD
    mh = l.get("MACD_Hist")
    if pd.notna(mh):
        add("MACD", 5 + 5 * np.sign(mh) * min(abs(mh) / (c * 0.02 + 1e-9), 1), 0.7)
    else: add_na("MACD", 0.7)

    # RSI
    rsi_v = l.get("RSI14")
    if pd.notna(rsi_v): add("RSI", float(rsi_v) / 10, 0.7)
    else: add_na("RSI", 0.7)

    # Stochastic
    stk = l.get("StochK")
    if pd.notna(stk): add("Stochastic", float(stk) / 10, 1.2)
    else: add_na("Stochastic", 1.2)

    # Vortex (VI+ − VI−)
    vi_p = l.get("VI_Plus"); vi_m = l.get("VI_Minus")
    if pd.notna(vi_p) and pd.notna(vi_m):
        vd = float(vi_p) - float(vi_m)
        add("Vortex", 5 + 5 * np.sign(vd) * min(abs(vd) * 5, 1), 1.2)
    else: add_na("Vortex", 1.2)

    # Momentum (ROC)
    roc = l.get("ROC")
    if pd.notna(roc):
        add("Momentum", 5 + 5 * np.sign(roc) * min(abs(roc) / 10, 1), 0.8)
    else: add_na("Momentum", 0.8)

    # PSAR
    psv = l.get("PSAR")
    if pd.notna(psv): add("PSAR", 8 if c > psv else 2, 1.8)
    else: add_na("PSAR", 1.8)

    # DMI (PlusDI − MinusDI)
    pdi = l.get("PlusDI"); mdi = l.get("MinusDI")
    if pd.notna(pdi) and pd.notna(mdi):
        dd = float(pdi) - float(mdi)
        add("DMI", 5 + 5 * np.sign(dd) * min(abs(dd) / 20, 1), 1.8)
    else: add_na("DMI", 1.8)

    # MFI
    mfi = l.get("MFI")
    if pd.notna(mfi): add("MFI", float(mfi) / 10, 0.7)
    else: add_na("MFI", 0.7)

    # Fisher
    fi = l.get("Fisher")
    if pd.notna(fi): add("Fisher", 5 + 5 * np.sign(fi) * min(abs(fi), 1), 0.7)
    else: add_na("Fisher", 0.7)

    # ADX Momentum
    ax = l.get("ADX")
    if pd.notna(ax) and pd.notna(roc):
        add("ADX Momentum", 5 + 5 * np.sign(roc) * min(float(ax) / 30, 1), 1.8)
    else: add_na("ADX Momentum", 1.8)

    # Supertrend
    std = l.get("ST_Dir")
    if pd.notna(std) and int(std) != 0:
        add("Supertrend", 10 if int(std) == 1 else 0, 1.8)
    else: add_na("Supertrend", 1.8)

    # ZL EMA
    zl = l.get("ZLEMA")
    if pd.notna(zl): add("ZL EMA", 8 if c > zl else 2, 2.0)
    else: add_na("ZL EMA", 2.0)

    # Chandelier Exit
    ced = l.get("CE_Dir")
    if pd.notna(ced) and int(ced) != 0:
        add("Chandelier Exit", 10 if int(ced) == 1 else 0, 1.8)
    else: add_na("Chandelier Exit", 1.8)

    # Fibonacci Zone
    try:
        _, fib_score = fib_position(df, 120)
        add("Fibonacci Zone", fib_score, 1.6)
    except Exception: add_na("Fibonacci Zone", 1.6)

    # Overall — weighted average of VALID rows only, with coverage shrink
    # toward neutral (5.0) when many indicators are missing (short series).
    valid_rows = [r for r in rows if not pd.isna(r["Score"])]
    total_possible_w = sum(r["Weight"] for r in rows) or 1.0
    if valid_rows:
        tw = sum(r["Weight"] for r in valid_rows)
        raw_ov = sum(r["Score"] * r["Weight"] for r in valid_rows) / tw if tw > 0 else 5.0
        coverage = tw / total_possible_w
        conf = min(1.0, coverage / 0.70)   # full confidence once ≥70% weight present
        ov = 5.0 + (raw_ov - 5.0) * conf
    else:
        ov = 5.0
    ov = round(ov, 1)

    if ov >= 8.0: lbl = "Strong Bullish"
    elif ov >= 6.5: lbl = "Bullish"
    elif ov >= 4.0: lbl = "Neutral/Mixed"
    elif ov >= 2.5: lbl = "Bearish"
    else: lbl = "Strong Bearish"

    return pd.DataFrame(rows), ov, lbl

# ═══ EXPANDABLE CHART PLOTTER ═══
CHART_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToAdd": ["drawline", "drawrect", "eraseshape"],
}

def _plot_chart(fig, key, default_height=520, show_expand=True):
    """Plot a Plotly figure with optional expand toggle + TradingView-style modebar."""
    expand = False
    if show_expand:
        expand = st.checkbox("🔍 Expand chart", key=f"expand_{key}")
    if expand:
        fig.update_layout(height=int(default_height * 1.7))
    cfg = dict(CHART_CONFIG)
    cfg["toImageButtonOptions"] = {"format": "png", "scale": 2, "filename": f"{key}_chart"}
    st.plotly_chart(fig, use_container_width=True, config=cfg)

# ═══ CHARTS ═══
def pc(df, title, ovs=None, sai_=True, sig=True, cst=None):
    """Price candlestick chart with optional overlays.
    SuperAI line is colored green (bullish) / red (bearish) — closer to
    the TradingView SuperAI Magic Trend look."""
    cc = _candle_colors()
    f = pgo.Figure()
    f.add_trace(pgo.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                 low=df["Low"], close=df["Close"], name="Price",
                                 increasing_line_color=cc["inc"],
                                 decreasing_line_color=cc["dec"]))
    if ovs:
        for n, s, c, d in ovs:
            if s is not None and not s.isna().all():
                f.add_trace(pgo.Scatter(x=df.index, y=s, name=n,
                                         line=dict(color=c, width=1.8, dash=d or "solid")))
    # SuperAI dual-color line (green=bull, red=bear)
    if sai_ and "SuperAI" in df.columns and "SuperAI_Dir" in df.columns \
            and not df["SuperAI"].isna().all():
        bull_mask = df["SuperAI_Dir"] > 0
        bear_mask = df["SuperAI_Dir"] <= 0
        if bull_mask.any():
            f.add_trace(pgo.Scatter(x=df.index, y=df["SuperAI"].where(bull_mask),
                                     name="SuperAI (bull)",
                                     line=dict(color=cc["inc"], width=2.2),
                                     connectgaps=False))
        if bear_mask.any():
            f.add_trace(pgo.Scatter(x=df.index, y=df["SuperAI"].where(bear_mask),
                                     name="SuperAI (bear)",
                                     line=dict(color=cc["dec"], width=2.2),
                                     connectgaps=False))
    if "CE_Stop" in df.columns and df["CE_Stop"].notna().any():
        f.add_trace(pgo.Scatter(x=df.index, y=df["CE_Stop"], name="Chandelier Exit",
                                 line=dict(color="#f59e0b", width=1.4, dash="dot")))
    if sig and "SuperAI_Dir" in df.columns:
        b = df[(df["SuperAI_Dir"].shift() <= 0) & (df["SuperAI_Dir"] > 0)]
        s = df[(df["SuperAI_Dir"].shift() >= 0) & (df["SuperAI_Dir"] < 0)]
        if len(b):
            f.add_trace(pgo.Scatter(x=b.index, y=b["Low"] * 0.985, mode="markers+text",
                                     name="Buy",
                                     marker=dict(symbol="triangle-up", size=14, color=cc["inc"]),
                                     text=["Buy"] * len(b), textposition="bottom center",
                                     textfont=dict(size=9, color=cc["inc"],
                                                    family="JetBrains Mono")))
        if len(s):
            f.add_trace(pgo.Scatter(x=s.index, y=s["High"] * 1.015, mode="markers+text",
                                     name="Sell",
                                     marker=dict(symbol="triangle-down", size=14, color=cc["dec"]),
                                     text=["Sell"] * len(s), textposition="top center",
                                     textfont=dict(size=9, color=cc["dec"],
                                                    family="JetBrains Mono")))
    f.update_layout(
        title=dict(text=f"{title} · {st.session_state.get('tf_sel', '1Y')}", font=dict(size=15)),
        height=520, **_chart_layout(),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02, x=0),
        margin=dict(l=50, r=30, t=60, b=40), yaxis_title="Price (₹)",
        xaxis=dict(gridcolor=_grid_color()),
        yaxis=dict(gridcolor=_grid_color()),
    )
    return f

def _multi_panel(df, name, panel_title, series_specs, hlines=None):
    cc = _candle_colors()
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                      vertical_spacing=0.06, subplot_titles=("Price", panel_title))
    f.add_trace(pgo.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                 low=df["Low"], close=df["Close"], name="Price",
                                 increasing_line_color=cc["inc"],
                                 decreasing_line_color=cc["dec"]), row=1, col=1)
    for label, series, color in series_specs:
        if series is not None and not series.isna().all():
            f.add_trace(pgo.Scatter(x=df.index, y=series, name=label,
                                     line=dict(color=color, width=1.4)), row=2, col=1)
    if hlines:
        for y, color in hlines:
            f.add_hline(y=y, line_dash="dash", line_color=color, row=2, col=1)
    f.update_layout(height=520, **_chart_layout(),
                    xaxis_rangeslider_visible=False,
                    margin=dict(l=50, r=30, t=60, b=40), yaxis_title="Price (₹)",
                    xaxis=dict(gridcolor=_grid_color()),
                    yaxis=dict(gridcolor=_grid_color()))
    return f

def schart(df, cat, name):
    c = cat.lower(); cc = _candle_colors()
    if "candle" in c: return pc(df, name)
    if "rsi" in name.lower():
        return _multi_panel(df, name, "RSI", [("RSI14", df["RSI14"], "#2962ff")],
                            hlines=[(70, cc["dec"]), (30, cc["inc"])])
    if "macd" in name.lower():
        f = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                          vertical_spacing=0.06, subplot_titles=("Price", "MACD"))
        f.add_trace(pgo.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                     low=df["Low"], close=df["Close"], name="Price",
                                     increasing_line_color=cc["inc"],
                                     decreasing_line_color=cc["dec"]), row=1, col=1)
        f.add_trace(pgo.Scatter(x=df.index, y=df["MACD"], name="MACD",
                                 line=dict(color="#2962ff", width=1.4)), row=2, col=1)
        f.add_trace(pgo.Scatter(x=df.index, y=df["MACD_Sig"], name="Signal",
                                 line=dict(color="#ffb74d", width=1.4)), row=2, col=1)
        colors = [cc["inc"] if v >= 0 else cc["dec"] for v in df["MACD_Hist"].fillna(0)]
        f.add_trace(pgo.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram",
                             marker_color=colors), row=2, col=1)
        f.update_layout(height=520, **_chart_layout(),
                        xaxis_rangeslider_visible=False,
                        margin=dict(l=50, r=30, t=60, b=40), yaxis_title="Price (₹)",
                        xaxis=dict(gridcolor=_grid_color()),
                        yaxis=dict(gridcolor=_grid_color()))
        return f
    if "stoch" in name.lower() and "rsi" not in name.lower():
        return _multi_panel(df, name, "Stochastic",
                            [("%K", df["StochK"], "#2962ff"), ("%D", df["StochD"], "#ffb74d")],
                            hlines=[(80, cc["dec"]), (20, cc["inc"])])
    if "bollinger" in name.lower():
        return pc(df, name, ovs=[
            ("BB Upper", df["BB_Upper"], cc["dec"], "dash"),
            ("BB Mid", df["BB_Mid"], "#ffb74d", "solid"),
            ("BB Lower", df["BB_Lower"], cc["inc"], "dash"),
        ], sai_=False)
    if "supertrend" in name.lower() or "super" in name.lower():
        return pc(df, name, ovs=[("Supertrend", df["Supertrend"], "#2962ff", "solid")], sai_=False)
    if "keltner" in name.lower():
        return pc(df, name, ovs=[
            ("KC Upper", df["KC_Upper"], cc["dec"], "dash"),
            ("KC Mid", df["KC_Mid"], "#ffb74d", "solid"),
            ("KC Lower", df["KC_Lower"], cc["inc"], "dash"),
        ], sai_=False)
    if "adx" in name.lower() or "dmi" in name.lower():
        return _multi_panel(df, name, "ADX / DMI",
                            [("ADX", df["ADX"], "#7c3aed"),
                             ("+DI", df["PlusDI"], cc["inc"]),
                             ("−DI", df["MinusDI"], cc["dec"])],
                            hlines=[(25, "#ffb74d")])
    if "cci" in name.lower():
        return _multi_panel(df, name, "CCI", [("CCI", df["CCI"], "#2962ff")],
                            hlines=[(100, cc["dec"]), (-100, cc["inc"])])
    if "williams" in name.lower():
        return _multi_panel(df, name, "Williams %R", [("W%R", df["WilliamsR"], "#2962ff")],
                            hlines=[(-20, cc["dec"]), (-80, cc["inc"])])
    if "vwap" in name.lower():
        return pc(df, name, ovs=[("VWAP20", df["VWAP20"], "#ffb74d", "solid")], sai_=False)
    if "volume" in name.lower() or "obv" in name.lower() or "mfi" in name.lower():
        f = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                          vertical_spacing=0.06, subplot_titles=("Price", "Volume"))
        f.add_trace(pgo.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                     low=df["Low"], close=df["Close"], name="Price",
                                     increasing_line_color=cc["inc"],
                                     decreasing_line_color=cc["dec"]), row=1, col=1)
        vcol = [cc["inc"] if g else cc["dec"] for g in df["IsGreen"].fillna(False)]
        f.add_trace(pgo.Bar(x=df.index, y=df["Volume"], name="Volume",
                             marker_color=vcol, opacity=0.75), row=2, col=1)
        f.update_layout(height=520, **_chart_layout(),
                        xaxis_rangeslider_visible=False,
                        margin=dict(l=50, r=30, t=60, b=40), yaxis_title="Price (₹)",
                        xaxis=dict(gridcolor=_grid_color()),
                        yaxis=dict(gridcolor=_grid_color()))
        return f
    return pc(df, name)

# ═══ MASTER CHART (screenshot-style single-page view) ═══
def _extract_past_signals(df, max_n=25):
    """Extract SuperAI buy/sell crossovers with P&L vs current price."""
    try:
        if "SuperAI_Dir" not in df.columns: return pd.DataFrame()
        b = df[(df["SuperAI_Dir"].shift() <= 0) & (df["SuperAI_Dir"] > 0)].copy()
        s = df[(df["SuperAI_Dir"].shift() >= 0) & (df["SuperAI_Dir"] < 0)].copy()
        b["Signal"] = "BUY"; b["SignalPrice"] = b["Low"]
        s["Signal"] = "SELL"; s["SignalPrice"] = s["High"]
        combined = pd.concat([b, s]).sort_index(ascending=False).head(max_n)
        if combined.empty: return pd.DataFrame()
        current = float(df["Close"].iloc[-1])
        rows = []
        for idx, row in combined.iterrows():
            price = float(row["SignalPrice"])
            if price <= 0: continue
            pnl = (current / price - 1) * 100 if row["Signal"] == "BUY" \
                  else (1 - current / price) * 100
            try:
                date_str = idx.strftime("%d %b %Y") if hasattr(idx, "strftime") else str(idx)
            except Exception:
                date_str = str(idx)
            rows.append({"Date": date_str, "Signal": row["Signal"], "Price": price,
                         "PnL": pnl, "Win": pnl > 0})
        return pd.DataFrame(rows)
    except Exception as e:
        logging.warning(f"_extract_past_signals: {e}")
        return pd.DataFrame()

def _render_past_signals_html(sig_df):
    if sig_df is None or sig_df.empty:
        return ('<div class="master-panel"><div style="padding:1rem;color:var(--text-muted);">'
                'No signals detected in the current view.</div></div>')
    wins = int(sig_df["Win"].sum()); total = len(sig_df)
    win_rate = (wins / total * 100) if total > 0 else 0
    avg_pnl = float(sig_df["PnL"].mean()) if total > 0 else 0
    wr_color = "var(--green-bright)" if win_rate >= 50 else "var(--red-bright)"
    pnl_color = "var(--green-bright)" if avg_pnl >= 0 else "var(--red-bright)"
    summary = (
        f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:.6rem;margin-bottom:.8rem;">'
        f'<div class="metric-card"><div class="mlabel">Total Signals</div>'
        f'<div class="mvalue">{total}</div></div>'
        f'<div class="metric-card"><div class="mlabel">Win Rate</div>'
        f'<div class="mvalue" style="color:{wr_color};">{win_rate:.0f}%</div></div>'
        f'<div class="metric-card"><div class="mlabel">Avg P&L</div>'
        f'<div class="mvalue" style="color:{pnl_color};">{avg_pnl:+.1f}%</div></div>'
        f'</div>'
    )
    rows_html = ""
    for _, r in sig_df.iterrows():
        type_cls = "buy" if r["Signal"] == "BUY" else "sell"
        pnl_cls = "pos" if r["PnL"] >= 0 else "neg"
        rows_html += (f'<div class="signal-row">'
                      f'<span class="sr-date">{r["Date"]}</span>'
                      f'<span class="sr-type {type_cls}">{r["Signal"]}</span>'
                      f'<span class="sr-price">₹{r["Price"]:,.2f}</span>'
                      f'<span class="sr-pnl {pnl_cls}">{r["PnL"]:+.2f}%</span></div>')
    return summary + f'<div class="master-panel">{rows_html}</div>'

def _render_breakdown_html(sc_df, ov_score, ov_lbl):
    """Indicator breakdown table — handles 'n/a' rows gracefully (audit #7)."""
    if sc_df is None or sc_df.empty:
        return '<div class="master-panel">No indicator data.</div>'
    sc = sc_df.copy()
    valid = sc[sc["Score"].notna()].copy()
    valid["Weighted"] = valid["Score"] * valid["Weight"]
    total_w = float(valid["Weight"].sum()) if not valid.empty else 0.0
    total_wtd = float(valid["Weighted"].sum()) if not valid.empty else 0.0

    html = '<div class="master-panel"><table class="breakdown-table"><thead><tr>'
    html += ('<th>Indicator</th><th>State</th>'
             '<th style="text-align:right;">Score</th>'
             '<th style="text-align:right;">Weight</th>'
             '<th style="text-align:right;">Score × Weight</th></tr></thead><tbody>')
    for _, r in sc.iterrows():
        if pd.isna(r["Score"]):
            html += (f'<tr><td><strong>{r["Indicator"]}</strong></td>'
                     f'<td class="state-neutral">n/a</td>'
                     f'<td class="num">—</td>'
                     f'<td class="num">{r["Weight"]:.1f}</td>'
                     f'<td class="num">—</td></tr>')
        else:
            state_cls = ("state-bullish" if r["State"] == "Bullish"
                         else "state-bearish" if r["State"] == "Bearish"
                         else "state-neutral")
            wtd = r["Score"] * r["Weight"]
            html += (f'<tr><td><strong>{r["Indicator"]}</strong></td>'
                     f'<td class="{state_cls}">{r["State"]}</td>'
                     f'<td class="num">{r["Score"]:.1f}</td>'
                     f'<td class="num">{r["Weight"]:.1f}</td>'
                     f'<td class="num">{wtd:.2f}</td></tr>')
    html += (f'<tr class="total-row">'
             f'<td>OVERALL</td>'
             f'<td>{ov_lbl}</td>'
             f'<td class="num" style="color:var(--green-bright);">{ov_score:.1f} / 10</td>'
             f'<td class="num">{total_w:.1f}</td>'
             f'<td class="num">{total_wtd:.2f}</td></tr></tbody></table></div>')
    return html

def _render_prediction_html(ov_score, ov_lbl):
    """Overall Prediction verdict box."""
    if ov_lbl == "Strong Bullish":
        color = "var(--green-bright)"; pill_cls = "pill-sb"; icon = "🚀"
    elif ov_lbl == "Bullish":
        color = "var(--green)"; pill_cls = "pill-b"; icon = "📈"
    elif ov_lbl == "Neutral/Mixed":
        color = "var(--accent)"; pill_cls = "pill-h"; icon = "⚖️"
    elif ov_lbl == "Bearish":
        color = "var(--red)"; pill_cls = "pill-s"; icon = "📉"
    else:
        color = "var(--red-bright)"; pill_cls = "pill-ss"; icon = "🔻"
    return (
        f'<div class="prediction-box" style="border-color:{color};">'
        f'<div class="prediction-label">Overall Prediction · Weighted by indicator importance</div>'
        f'<div style="display:flex;align-items:baseline;gap:1rem;flex-wrap:wrap;">'
        f'<div class="prediction-value" style="color:{color};">{ov_score:.1f}'
        f'<span style="font-size:1rem;color:var(--text-muted);">/10</span></div>'
        f'<span class="pill {pill_cls}" style="font-size:.9rem;padding:.4rem 1rem;">'
        f'{icon} {ov_lbl}</span>'
        f'</div><div class="prediction-sub">Composite = Σ(Score × Weight) ÷ Σ(Weight). '
        f'Indicators weighted by historical predictive power. Unavailable indicators '
        f'are marked n/a and excluded from the average.</div></div>'
    )

def render_master_chart(df, ticker):
    st.markdown(f"### ⭐ Master Chart · {ticker}")
    st.caption("Single-page view: SuperAI Magic Trend · Past Signals · Indicator "
               "Breakdown · Overall Prediction — replicating the TradingView layout.")

    # ── 1. Main SuperAI chart ──
    st.markdown("#### 📈 SuperAI Magic Trend")
    try:
        fig = pc(df, f"{ticker} · SuperAI Magic Trend", sai_=True, sig=True)
        _plot_chart(fig, key="master_main", default_height=520, show_expand=True)
    except Exception as e:
        st.error(f"Master chart failed: {e}")

    # ── 2. Past Signals ──
    st.markdown("#### 📜 Past Signals")
    sig_df = _extract_past_signals(df, max_n=25)
    st.markdown(_render_past_signals_html(sig_df), unsafe_allow_html=True)

    # ── 3. Indicator Breakdown ──
    st.markdown("#### 📊 Indicator Breakdown · State · Score × Weight")
    try:
        sc_df, ov_score, ov_lbl = sc_master(df)
        st.markdown(_render_breakdown_html(sc_df, ov_score, ov_lbl),
                    unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Indicator breakdown failed: {e}")
        ov_score, ov_lbl = 5.0, "Neutral/Mixed"

    # ── 4. Overall Prediction ──
    st.markdown("#### 🎯 Overall Prediction")
    st.markdown(_render_prediction_html(ov_score, ov_lbl), unsafe_allow_html=True)

    # ── 5. Momentum Score cross-check ──
    try:
        msc_score, msc_lbl, _ = mscore(df)
        if msc_lbl not in ("No Data", "Insufficient"):
            st.markdown(
                f'<div class="master-panel" style="margin-top:.8rem;">'
                f'<div class="prediction-label">Momentum Score (alternative view)</div>'
                f'<div style="display:flex;align-items:baseline;gap:1rem;">'
                f'<div style="font-size:1.3rem;font-weight:800;font-family:var(--font-mono);'
                f'color:var(--text-bright);">{msc_score:.2f}/10</div>'
                f'<span class="pill pill-h">{msc_lbl}</span>'
                f'<span style="color:var(--text-muted);font-size:.82rem;">'
                f'· 14-indicator momentum composite</span>'
                f'</div></div>', unsafe_allow_html=True)
    except Exception: pass

# ═══ OVERVIEW TAB ═══
def render_overview(df, fund, ab=None):
    l = df.iloc[-1]
    c_raw = l.get("Close")
    c = 0.0 if c_raw is None or pd.isna(c_raw) else float(c_raw)
    prev_raw = df["Close"].iloc[-2] if len(df) > 1 else c
    prev = 0.0 if pd.isna(prev_raw) else float(prev_raw)
    chg = c - prev; chg_pct = (chg / prev * 100) if prev else 0
    sc, lb, _ = mscore(df)

    rsi_v = l.get("RSI14")
    rsi_v = 0.0 if (rsi_v is None or pd.isna(rsi_v)) else float(rsi_v)
    adx_v = l.get("ADX")
    adx_v = 0.0 if (adx_v is None or pd.isna(adx_v)) else float(adx_v)
    st_dir = l.get("ST_Dir")
    st_dir_val = 0 if (st_dir is None or pd.isna(st_dir)) else int(st_dir)
    st_val = l.get("Supertrend")
    st_val = 0.0 if (st_val is None or pd.isna(st_val)) else float(st_val)

    cols = st.columns(5)
    with cols[0]:
        cls = "pos" if chg_pct >= 0 else "neg"
        st.markdown(f'<div class="metric-card"><div class="mlabel">Price</div>'
                    f'<div class="mvalue">₹{c:,.2f}</div>'
                    f'<div class="msub {cls}">{chg_pct:+.2f}%</div></div>',
                    unsafe_allow_html=True)
    with cols[1]:
        rsi_lbl = "Overbought" if rsi_v > 70 else ("Oversold" if rsi_v < 30 else "Neutral")
        st.markdown(f'<div class="metric-card"><div class="mlabel">RSI (14)</div>'
                    f'<div class="mvalue">{rsi_v:.1f}</div>'
                    f'<div class="msub">{rsi_lbl}</div></div>', unsafe_allow_html=True)
    with cols[2]:
        adx_lbl = "Strong trend" if adx_v > 25 else "Weak trend"
        st.markdown(f'<div class="metric-card"><div class="mlabel">ADX</div>'
                    f'<div class="mvalue">{adx_v:.1f}</div>'
                    f'<div class="msub">{adx_lbl}</div></div>', unsafe_allow_html=True)
    with cols[3]:
        st_lbl = "▲ Bullish" if st_dir_val == 1 else "▼ Bearish"
        st_cls = "pos" if st_dir_val == 1 else "neg"
        st.markdown(f'<div class="metric-card"><div class="mlabel">Supertrend</div>'
                    f'<div class="mvalue">{st_lbl}</div>'
                    f'<div class="msub {st_cls}">₹{st_val:,.2f}</div></div>',
                    unsafe_allow_html=True)
    with cols[4]:
        st.markdown(f'<div class="metric-card"><div class="mlabel">Signal Score</div>'
                    f'<div class="mvalue">{sc:.1f}</div>'
                    f'<div class="msub">{lb}</div></div>', unsafe_allow_html=True)

    st.markdown("### Super Signal")
    pill_map = {"Strong Bullish": "pill-sb", "Bullish": "pill-b",
                "Neutral": "pill-h", "Bearish": "pill-s", "Strong Bearish": "pill-ss"}
    st.markdown(f'<span class="pill {pill_map.get(lb, "pill-h")}">{lb} · {sc:.1f}/10</span>',
                unsafe_allow_html=True)

    if ab:
        st.markdown("### Alpha / Beta Snapshot (vs Nifty 50)")
        acols = st.columns(4)
        with acols[0]:
            ac = ("var(--green-bright)" if ab["alpha"] > 5
                  else ("var(--red)" if ab["alpha"] < -5 else "var(--text-bright)"))
            st.markdown(f'<div class="metric-card"><div class="mlabel">Alpha</div>'
                        f'<div class="mvalue" style="color:{ac};">{ab["alpha"]:+.2f}%</div>'
                        f'<div class="msub">Annualized excess</div></div>', unsafe_allow_html=True)
        with acols[1]:
            st.markdown(f'<div class="metric-card"><div class="mlabel">Beta</div>'
                        f'<div class="mvalue">{ab["beta"]:.2f}</div>'
                        f'<div class="msub">{ab["beta_label"]}</div></div>', unsafe_allow_html=True)
        with acols[2]:
            sc_c = ("var(--green-bright)" if ab["sharpe"] > 1
                    else ("var(--red)" if ab["sharpe"] < 0 else "var(--text-bright)"))
            st.markdown(f'<div class="metric-card"><div class="mlabel">Sharpe</div>'
                        f'<div class="mvalue" style="color:{sc_c};">{ab["sharpe"]:.2f}</div>'
                        f'<div class="msub">Risk-adjusted</div></div>', unsafe_allow_html=True)
        with acols[3]:
            st.markdown(f'<div class="metric-card"><div class="mlabel">Verdict</div>'
                        f'<div class="mvalue" style="font-size:1.1rem;">{ab["verdict"]}</div>'
                        f'<div class="msub">{ab["n_obs"]} trading days</div></div>',
                        unsafe_allow_html=True)

    if fund:
        st.markdown("### Key Fundamentals")
        fcols = st.columns(4)
        items = [("PE", fund.get("PE")), ("PB", fund.get("PB")),
                 ("ROE %", fund.get("ROE")), ("ROCE %", fund.get("ROCE")),
                 ("EPS Growth %", fund.get("EPSGrowth")),
                 ("Revenue Growth %", fund.get("RevenueGrowth")),
                 ("Debt/Equity", fund.get("DebtEquity")),
                 ("Operating Margin %", fund.get("OperatingMargin"))]
        for i, (lbl, val) in enumerate(items):
            with fcols[i % 4]:
                v = _safe_num(val, ".2f", "—")
                st.markdown(f'<div class="metric-card"><div class="mlabel">{lbl}</div>'
                            f'<div class="mvalue">{v}</div></div>', unsafe_allow_html=True)

# ═══ PERIOD CONSENSUS TAB ═══
def render_period_consensus(ticker):
    with st.spinner("Computing period consensus..."):
        pcons = compute_all_period_consensus(ticker, period="2y")
    if not pcons:
        st.info("Not enough data for period consensus.")
        return
    st.markdown("### Period Consensus · 1D / 1M / 3M / 6M / 1Y")
    st.caption("Each period recomputes all 89 strategies on a fresh slice. Weights: "
               "1D=5% · 1M=10% · 3M=20% · 6M=25% · 1Y=40%. n/a strategies are excluded "
               "from vote totals.")
    order = ["1D", "1M", "3M", "6M", "1Y"]
    grid = '<div class="period-grid">'
    for pk in order:
        if pk not in pcons: continue
        d = pcons[pk]; ovr = d["overall"]
        cls = ("pill-sb" if ovr == "STRONG BUY" else "pill-b" if ovr == "BUY"
               else "pill-ss" if ovr == "STRONG SELL" else "pill-s" if ovr == "SELL"
               else "pill-h")
        color = ("var(--green-bright)" if "BUY" in ovr
                 else ("var(--red-bright)" if "SELL" in ovr else "var(--accent)"))
        grid += (f'<div class="period-card"><div class="plabel">{d["label"]}</div>'
                 f'<div class="pvalue" style="color: {color};">{d["composite"]:.2f}</div>'
                 f'<div class="psub"><span class="pill {cls}">{ovr}</span></div>'
                 f'<div class="psub">B:{d["buy_votes"]} S:{d["sell_votes"]} H:{d["hold_votes"]}</div>'
                 f'<div class="psub">T:{d["tech_score"]:.1f} F:{d["fin_score"]:.1f} '
                 f'α:{d["alpha_score"]:.1f}</div>'
                 f'</div>')
    grid += '</div>'
    st.markdown(grid, unsafe_allow_html=True)

# ═══ ALPHA/BETA TAB ═══
def _alpha_beta_chart(df_raw):
    try:
        bench = get_benchmark_data()
        if bench is None or df_raw is None or df_raw.empty: return None
        sr = df_raw["Close"].pct_change().dropna()
        br = bench["Close"].pct_change().dropna()
        try:
            if hasattr(sr.index, "tz") and sr.index.tz is not None:
                sr.index = sr.index.tz_convert(None)
            if hasattr(br.index, "tz") and br.index.tz is not None:
                br.index = br.index.tz_convert(None)
        except Exception: pass
        common = sr.index.intersection(br.index)
        if len(common) < 120: return None
        common = common[-252:]
        stock_cum = (1 + sr.loc[common]).cumprod() * 100
        bench_cum = (1 + br.loc[common]).cumprod() * 100
        cc = _candle_colors()
        f = pgo.Figure()
        f.add_trace(pgo.Scatter(x=common, y=stock_cum, name="Stock",
                                 line=dict(color=cc["inc"], width=2.2)))
        f.add_trace(pgo.Scatter(x=common, y=bench_cum, name="Nifty 50",
                                 line=dict(color="#f59e0b", width=1.8, dash="dot")))
        f.update_layout(height=400, **_chart_layout(),
                        margin=dict(l=50, r=30, t=30, b=40),
                        legend=dict(orientation="h", y=1.05, x=0),
                        xaxis=dict(gridcolor=_grid_color()),
                        yaxis=dict(gridcolor=_grid_color(), title="Indexed (100 = start)"),
                        hovermode="x unified")
        return f
    except Exception as e:
        logging.warning(f"_alpha_beta_chart: {e}")
        return None

def render_alpha_beta(df_raw, ab, df_ind=None):
    st.markdown("### ⚖️ Alpha & Beta Analysis · vs Nifty 50")
    st.caption("Alpha = annualized excess return above beta-adjusted benchmark. "
               "Beta = sensitivity to Nifty 50 (1.0 = market-like, >1.3 = aggressive, "
               "<0.8 = defensive).")
    if ab is None:
        st.info("Insufficient data for alpha/beta.")
        return

    verdict = ab["verdict"]
    v_color = ("var(--green-bright)" if verdict == "Excellent"
               else "var(--green)" if verdict == "Good"
               else "var(--accent)" if verdict == "Positive"
               else "var(--text-muted)" if verdict == "Neutral"
               else "var(--red)")
    st.markdown(
        f'<div class="card" style="border-left: 4px solid {v_color};">'
        f'<div class="mlabel">Overall Verdict</div>'
        f'<div style="font-size: 1.5rem; font-weight: 800; color: {v_color};">{verdict}</div>'
        f'<div class="msub">Alpha {ab["alpha"]:+.2f}% · Beta {ab["beta"]:.2f} '
        f'({ab["beta_label"]}) · Sharpe {ab["sharpe"]:.2f} · {ab["n_obs"]} days</div></div>',
        unsafe_allow_html=True)

    cols = st.columns(4)
    with cols[0]:
        ac = ("var(--green-bright)" if ab["alpha"] > 5
              else ("var(--red)" if ab["alpha"] < -5 else "var(--text-bright)"))
        st.markdown(f'<div class="metric-card"><div class="mlabel">Alpha (annualized)</div>'
                    f'<div class="mvalue" style="color: {ac};">{ab["alpha"]:+.2f}%</div>'
                    f'<div class="msub">Excess return vs benchmark</div></div>',
                    unsafe_allow_html=True)
    with cols[1]:
        st.markdown(f'<div class="metric-card"><div class="mlabel">Beta</div>'
                    f'<div class="mvalue">{ab["beta"]:.2f}</div>'
                    f'<div class="msub">{ab["beta_label"]}</div></div>', unsafe_allow_html=True)
    with cols[2]:
        sc_c = ("var(--green-bright)" if ab["sharpe"] > 1
                else ("var(--red)" if ab["sharpe"] < 0 else "var(--text-bright)"))
        st.markdown(f'<div class="metric-card"><div class="mlabel">Sharpe Ratio</div>'
                    f'<div class="mvalue" style="color: {sc_c};">{ab["sharpe"]:.2f}</div>'
                    f'<div class="msub">Return per unit total risk</div></div>',
                    unsafe_allow_html=True)
    with cols[3]:
        st.markdown(f'<div class="metric-card"><div class="mlabel">Sortino Ratio</div>'
                    f'<div class="mvalue">{ab["sortino"]:.2f}</div>'
                    f'<div class="msub">Downside-adjusted</div></div>', unsafe_allow_html=True)

    st.markdown("#### Detailed Metrics")
    cols2 = st.columns(4)
    up_c = ab.get("up_capture"); dn_c = ab.get("down_capture")
    metrics2 = [
        ("Information Ratio", f'{ab["info_ratio"]:.2f}'),
        ("R² vs Nifty", f'{ab["r_squared"]:.2f}'),
        ("Tracking Error", f'{ab["tracking_error"]:.2f}%'),
        ("Max Drawdown (1Y)", f'{ab["max_dd"]:.1f}%'),
        ("Stock Annual Return", f'{ab["stock_annual"]:+.2f}%'),
        ("Nifty Annual Return", f'{ab["bench_annual"]:+.2f}%'),
        ("Up Capture", f'{up_c:.0f}%' if up_c is not None else "—"),
        ("Down Capture", f'{dn_c:.0f}%' if dn_c is not None else "—"),
    ]
    for i, (lbl, val) in enumerate(metrics2):
        with cols2[i % 4]:
            st.markdown(f'<div class="metric-card"><div class="mlabel">{lbl}</div>'
                        f'<div class="mvalue" style="font-size: 1.05rem;">{val}</div></div>',
                        unsafe_allow_html=True)

    st.markdown("#### Performance vs Nifty 50 · 1Y Normalized")
    fig = _alpha_beta_chart(df_raw)
    if fig:
        _plot_chart(fig, key="alpha_beta_cmp", default_height=400, show_expand=True)
    else:
        st.caption("Chart unavailable.")

    if df_ind is not None:
        st.markdown("#### Alpha & Beta Strategy Verdicts (10 strategies)")
        rows = []
        for name, m in STRAT.items():
            if m["cat"] not in ("Alpha", "Beta"): continue
            try: sg, rs = m["f"](df_ind)
            except Exception as e: sg, rs = "HOLD", f"Error: {e}"
            rows.append({"Strategy": name, "Category": m["cat"], "Signal": sg,
                         "Reason": rs, "Weight": m["w"]})
        if rows:
            tbl = pd.DataFrame(rows)
            signal_icon = {"BUY": "🟢 BUY", "SELL": "🔴 SELL", "HOLD": "⚪ HOLD"}
            tbl["Signal"] = tbl["Signal"].map(signal_icon)
            st.dataframe(tbl, use_container_width=True, hide_index=True)

# ═══ STRATEGIES TAB ═══
def render_strategies(df, fund):
    res = run_all(df, include_guru=True, include_alpha_beta=True, fund=fund)
    rows = []
    for n, r in res.items():
        rows.append({"Strategy": n, "Category": r["cat"], "Signal": r["signal"],
                      "Reason": r["reason"], "Weight": r["weight"]})
    tbl = pd.DataFrame(rows)
    signal_icon = {"BUY": "🟢 BUY", "SELL": "🔴 SELL", "HOLD": "⚪ HOLD"}
    tbl["Signal"] = tbl["Signal"].map(signal_icon)
    cat_order = ["Trend", "Momentum", "Mean Rev", "Volume", "Volatility", "Candle",
                 "Breakout", "Composite", "Alpha", "Beta", "Guru"]
    tbl["_o"] = tbl["Category"].map({c: i for i, c in enumerate(cat_order)})
    tbl = tbl.sort_values(["_o", "Strategy"]).drop(columns="_o").reset_index(drop=True)
    cat_counts = tbl["Category"].value_counts()
    st.caption(f"Total: {len(tbl)} · " + " · ".join([f"{c}: {n}" for c, n in cat_counts.items()]))
    st.dataframe(tbl, use_container_width=True, height=600)

# ═══ GURU TAB ═══
def _guru_card(name, r, pill_cls):
    desc = STRAT[name]["desc"]; weight = r["weight"]; reason = r["reason"]; sig = r["signal"]
    st.markdown(
        f'<div class="guru-card"><div class="guru-header">'
        f'<div><div class="guru-name">{name}</div>'
        f'<div class="guru-tag">GURU · Weight {weight:.1f}</div></div>'
        f'<span class="pill {pill_cls}">{sig}</span></div>'
        f'<div style="font-size:.76rem;color:var(--text-muted);line-height:1.4;">{desc}</div>'
        f'<div style="margin-top:.6rem;font-family:var(--font-mono);font-size:.8rem;'
        f'color:var(--text-bright);">→ {reason}</div></div>', unsafe_allow_html=True)

def render_guru(df, fund):
    res = run_all(df, include_guru=True, include_alpha_beta=True, fund=fund)
    guru_items = [(n, r) for n, r in res.items() if r["cat"] == "Guru"]
    if not guru_items:
        st.info("No Guru frameworks configured.")
        return
    st.markdown("### 🏆 22 Guru Frameworks · 50-Year Proven")
    buys = [(n, r) for n, r in guru_items if r["signal"] == "BUY" and not _is_na_sig(r.get("reason"))]
    sells = [(n, r) for n, r in guru_items if r["signal"] == "SELL" and not _is_na_sig(r.get("reason"))]
    holds = [(n, r) for n, r in guru_items if r["signal"] == "HOLD" and not _is_na_sig(r.get("reason"))]
    na_items = [(n, r) for n, r in guru_items if _is_na_sig(r.get("reason"))]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="mlabel">🟢 BUY</div>'
                    f'<div class="mvalue" style="color:var(--green-bright)">{len(buys)}</div>'
                    f'<div class="msub">of {len(guru_items)}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="mlabel">⚪ HOLD</div>'
                    f'<div class="mvalue" style="color:var(--accent)">{len(holds)}</div>'
                    f'<div class="msub">of {len(guru_items)}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="mlabel">🔴 SELL</div>'
                    f'<div class="mvalue" style="color:var(--red-bright)">{len(sells)}</div>'
                    f'<div class="msub">of {len(guru_items)}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="mlabel">⚫ n/a</div>'
                    f'<div class="mvalue" style="color:var(--text-muted)">{len(na_items)}</div>'
                    f'<div class="msub">of {len(guru_items)}</div></div>', unsafe_allow_html=True)

    for label, lst, pc_ in [("### 🟢 BUY Signals", buys, "pill-sb"),
                            ("### ⚪ HOLD Signals", holds, "pill-h"),
                            ("### 🔴 SELL Signals", sells, "pill-s")]:
        if lst:
            st.markdown(label)
            for name, r in lst: _guru_card(name, r, pc_)
    if na_items:
        with st.expander(f"⚫ n/a · {len(na_items)} gurus — missing fundamentals"):
            for name, r in na_items: _guru_card(name, r, "pill-h")

# ═══ CHARTS TAB ═══
def render_charts(df):
    chart_types = [("Price + SuperAI", "candle", "candle"), ("RSI Panel", "rsi", "rsi"),
                   ("MACD Panel", "macd", "macd"), ("Stochastic Panel", "stoch", "stoch"),
                   ("Bollinger Bands", "bollinger", "bollinger"), ("Supertrend", "supertrend", "supertrend"),
                   ("Keltner Channels", "keltner", "keltner"), ("ADX / DMI", "adx", "adx"),
                   ("CCI Panel", "cci", "cci"), ("Williams %R", "williams", "williams"),
                   ("VWAP Overlay", "vwap", "vwap"), ("Volume Panel", "volume", "volume")]
    labels = [t[0] for t in chart_types]
    sel = st.selectbox("Chart type", labels, key="chart_type_sel")
    match = next((t for t in chart_types if t[0] == sel), chart_types[0])
    _, cat, name = match
    try:
        fig = schart(df, cat, name)
        _plot_chart(fig, key="charts_tab", default_height=520, show_expand=True)
    except Exception as e:
        st.error(f"Chart '{sel}' failed: {e}")
        try:
            fig = pc(df, name)
            _plot_chart(fig, key="charts_fallback", default_height=520, show_expand=True)
            st.caption("(Fallback: basic candlestick view)")
        except Exception as e2:
            st.warning(f"Could not render: {e2}")

# end of part 4
# ═══ TICKER TAPE RENDERER ═══
def render_ticker_tape():
    """Right-to-left marquee of live stock prices — mirrors global marquee."""
    q = tickq()
    if not q: return
    items = ""
    for x in q:
        chg = x["chg"]
        cls = "up" if chg >= 0 else "dn"
        arrow = "▲" if chg >= 0 else "▼"
        items += (f'<span class="tk {cls}"><span class="sym">{x["symbol"]}</span>'
                  f'<span class="px">₹{x["price"]:,.2f}</span>'
                  f'<span class="chg">{arrow} {chg:+.2f}%</span></span>')
    st.markdown(f'<div class="tkrw"><div class="tkr">{items}{items}</div></div>',
                unsafe_allow_html=True)

# ═══ STAGED SCANNER — Stage 2 ALL survivors + Filter 2 industry-grade ═══
def render_scanner():
    st.markdown("### 🔍 Universe Scanner · Full NSE + BSE")
    st.caption("**Stage 1** → technical screen across 5 periods. "
                "**Stage 2** → fundamentals + 22 Gurus + Alpha/Beta (ALL Stage-1 survivors). "
                "**Filter 2** → industry-grade: Tech 1Y>8 · Fin>8 · Guru Net>20 · Beta≥1 · "
                "Alpha%>5 · Alpha Percentile≥80th · R²≥0.4.")

    # Session state
    if "deep_scan_results" not in st.session_state:
        st.session_state.deep_scan_results = None
    if "deep_scan_tech" not in st.session_state:
        st.session_state.deep_scan_tech = None

    # ── Stage 1 controls ──
    col1, col2, col3 = st.columns(3)
    with col1:
        source = st.selectbox("Universe",
                              ["Nifty-100", "NSE only (all)",
                               "BSE only (all)", "NSE + BSE (all)"],
                              key="scan_src")
    with col2:
        min_mtech = st.slider("Min MTech (weighted)", 4.0, 9.0, 6.0, 0.1,
                              key="scan_mtech",
                              help="Weighted multi-period technical score. "
                                   "1D=5% · 1M=10% · 3M=20% · 6M=25% · 1Y=40%")
    with col3:
        min_1y = st.slider("Min 1Y (hard floor)", 4.0, 9.0, 5.5, 0.1,
                           key="scan_1y",
                           help="1Y score must pass this. Prevents 1D-spike false positives.")

    # ── Stage 2 depth — ALL survivors by default ──
    colS2a, colS2b = st.columns([1, 2])
    with colS2a:
        scan_all = st.checkbox("Deep scan ALL Stage 1 survivors", value=True,
                                key="scan_all_s2",
                                help="Process EVERY ticker that passed Stage 1 — no cap. "
                                     "Uncheck to set a manual cap below.")
    with colS2b:
        if not scan_all:
            max_stage2_cap = st.slider("Stage 2 cap (when ALL unchecked)", 10, 500, 100, 10,
                                        key="scan_s2",
                                        help="Max survivors to deep-analyze.")
        else:
            max_stage2_cap = None
            st.caption("**ALL Stage-1 survivors will be deep-scanned** (8 workers in parallel). "
                       "Batches are cached 30 min.")

    # Resolve ticker list
    df_uni = uni()
    if source == "Nifty-100": tickers = N100
    elif source == "NSE only (all)":
        tickers = df_uni[df_uni["Exchange"] == "NSE"]["YFTicker"].dropna().unique().tolist()
    elif source == "BSE only (all)":
        tickers = df_uni[df_uni["Exchange"] == "BSE"]["YFTicker"].dropna().unique().tolist()
    else:
        tickers = df_uni["YFTicker"].dropna().unique().tolist()

    est_sec = estimate_scan_time(len(tickers))
    est_str = f"~{est_sec // 60} min {est_sec % 60}s" if est_sec >= 60 else f"~{est_sec}s"

    colA, colB = st.columns([2, 1])
    with colA: st.caption(f"📊 {source} · {len(tickers):,} tickers")
    with colB: st.caption(f"⏱ Est. stage 1: {est_str}")
    if len(tickers) > 1000 and est_sec > 120:
        st.warning(f"⚠️ {len(tickers):,} tickers may take {est_str}. "
                   f"Batches cached 30 min — reruns will be fast.")

    colRun, colClear = st.columns([3, 1])
    with colRun:
        run_clicked = st.button("🚀 Run Full Scan", key="run_scan", use_container_width=True)
    with colClear:
        if st.button("🗑️ Clear", key="clear_scan", use_container_width=True):
            st.session_state.deep_scan_results = None
            st.session_state.deep_scan_tech = None
            st.rerun()

    # ── Execution ──
    if run_clicked:
        st.markdown("#### Stage 1 — Technical Screening")
        progress1 = st.progress(0.0); status1 = st.empty()
        def cb1(done, total):
            progress1.progress(done / max(1, total)); status1.text(f"Stage 1: batches {done}/{total}")
        with st.spinner("Stage 1 — technical screening across 5 periods..."):
            df_tech = fast_scan_universe(
                tickers, min_mtech=min_mtech, min_1y=min_1y, min_6m=min_1y,
                progress_cb=cb1, batch_size=150, max_workers=8,
            )
        progress1.empty(); status1.empty()
        if df_tech.empty:
            st.warning("No stocks passed Stage 1. Loosen MTech or 1Y filters.")
            return
        st.success(f"✅ Stage 1: {len(df_tech)} stocks passed technical screening")

        # ── Stage 2: all survivors or capped ──
        if scan_all or max_stage2_cap is None:
            n_s2 = len(df_tech)
        else:
            n_s2 = min(max_stage2_cap, len(df_tech))

        if n_s2 > 300:
            st.info(f"⏱ Stage 2 running on {n_s2} tickers — may take ~{n_s2 * 3 // 60} min. "
                    f"8 workers in parallel. Cached 30 min.")
        st.markdown(f"#### Stage 2 — Deep Analysis · {n_s2} tickers")
        progress2 = st.progress(0.0); status2 = st.empty()
        def cb2(done, total):
            progress2.progress(done / max(1, total)); status2.text(f"Stage 2: {done}/{total}")
        with st.spinner("Stage 2 — fundamentals + 22 gurus + alpha/beta..."):
            df_final = deep_scan_candidates(
                df_tech,
                max_n=None if scan_all else max_stage2_cap,
                progress_cb=cb2, workers=8,
            )
        progress2.empty(); status2.empty()
        if df_final.empty:
            st.warning("Stage 2 produced no results.")
            return
        st.session_state.deep_scan_results = df_final
        st.session_state.deep_scan_tech = df_tech
        st.success(f"✅ Stage 2 complete: {len(df_final)} stocks analyzed")
        st.rerun()

    # ── Results display ──
    if st.session_state.get("deep_scan_results") is None:
        st.info("👆 Click **Run Full Scan** to begin. "
                "Stage 1 screens technicals, Stage 2 runs fundamentals + Gurus + Alpha/Beta.")
        return

    df_final = st.session_state.deep_scan_results
    df_tech = st.session_state.get("deep_scan_tech")

    st.markdown("---")
    colS1, colS2, colS3 = st.columns(3)
    with colS1:
        st.markdown(f'<div class="metric-card"><div class="mlabel">Stage 1</div>'
                    f'<div class="mvalue">{len(df_tech) if df_tech is not None else 0}</div>'
                    f'<div class="msub">passed technical</div></div>', unsafe_allow_html=True)
    with colS2:
        st.markdown(f'<div class="metric-card"><div class="mlabel">Stage 2</div>'
                    f'<div class="mvalue">{len(df_final)}</div>'
                    f'<div class="msub">deep analyzed</div></div>', unsafe_allow_html=True)
    with colS3:
        n_strong = int((df_final["Signal"] == "STRONG BUY").sum()) if "Signal" in df_final.columns else 0
        st.markdown(f'<div class="metric-card"><div class="mlabel">STRONG BUY</div>'
                    f'<div class="mvalue" style="color:var(--green-bright)">{n_strong}</div>'
                    f'<div class="msub">from Stage 2</div></div>', unsafe_allow_html=True)

    display_cols = ["Ticker", "Close", "MTech", "P1Y", "Tech 1Y",
                    "Fin", "Guru", "Guru Net", "Alpha %", "Alpha Percentile",
                    "Alpha Score", "Beta", "Sharpe", "R²", "Final", "Signal"]
    df_disp = df_final.copy()
    df_disp["Ticker"] = df_disp["YFTicker"].str.replace(r"\.(NS|BO)$", "", regex=True)
    avail_cols = [c for c in display_cols if c in df_disp.columns]

    # ═══════════════════════════════════════════════════════════
    # FILTER 2 (PRIMARY) — Industry-grade 7-condition screen
    # ═══════════════════════════════════════════════════════════
    st.markdown("## 🎯 Filter 2 — Industry-Grade Quality Screen")
    st.caption("**Default criteria**: Tech 1Y > 8 · Fin > 8 · Guru Net > 20 · Beta ≥ 1 · "
                "**Alpha % > 5** (exceptional band) · **Alpha Percentile ≥ 80** (top of screened set) · "
                "**R² ≥ 0.4** (noise gate). "
                "All sliders re-filter instantly from cached Stage-2 data.")

    f2a, f2b, f2c, f2d = st.columns(4)
    with f2a:
        f2_tech = st.slider("Tech 1Y >", 0.0, 10.0, 8.0, 0.1, key="f2_tech",
                             help="Full 59-strategy score on 1Y slice")
    with f2b:
        f2_fin = st.slider("Fin >", 0.0, 10.0, 8.0, 0.1, key="f2_fin",
                            help="Financial health: ROE, ROCE, D/E, cash, growth, PE, margin")
    with f2c:
        f2_guru = st.slider("Guru Net >", -100.0, 100.0, 20.0, 1.0, key="f2_guru",
                             help="Net guru bullishness. >20 blocks stocks like SPAL (−22.3).")
    with f2d:
        f2_beta = st.slider("Beta ≥", 0.0, 2.0, 1.0, 0.05, key="f2_beta",
                             help="Market sensitivity floor. ≥1 blocks defensive/sleepy stocks.")

    f2e, f2f, f2g = st.columns(3)
    with f2e:
        f2_alpha_pct = st.slider("Alpha % >", -20.0, 50.0, 5.0, 0.5, key="f2_alpha_pct",
                                  help="Raw annualized Jensen's alpha. "
                                       ">5% = exceptional band in institutional research. "
                                       "(Old threshold of 80% was mathematically impossible.)")
    with f2f:
        f2_alpha_pctile = st.slider("Alpha Percentile ≥", 0.0, 100.0, 80.0, 1.0,
                                     key="f2_alpha_pctile",
                                     help="Rank of Alpha % among Stage-2 survivors "
                                          "(≥80 ≈ top quintile of the screened set). "
                                          "Not a full-market percentile.")
    with f2g:
        f2_r2 = st.slider("R² ≥", 0.0, 1.0, 0.4, 0.05, key="f2_r2",
                           help="R² vs Nifty. Low-R² alpha is statistical noise, not skill.")

    filter2_df = apply_filter2(
        df_final,
        min_tech=f2_tech, min_fin=f2_fin,
        min_guru=f2_guru, min_beta=f2_beta,
        min_alpha_pct=f2_alpha_pct,
        min_alpha_pctile=f2_alpha_pctile,
        min_r2=f2_r2,
    )

    if filter2_df.empty:
        st.warning("❌ **No stocks passed ALL Filter 2 criteria.** "
                   "Check the diagnostic below to see which gate is the bottleneck.")
        st.markdown("##### 🔬 Diagnostic — how many stocks pass each individual criterion")
        n_tot = len(df_final)
        diag = []
        if "Tech 1Y" in df_final.columns:
            n_pass = int((df_final["Tech 1Y"].notna() & (df_final["Tech 1Y"] > f2_tech)).sum())
            diag.append(("Tech 1Y > " + f"{f2_tech:.1f}", n_pass, n_tot))
        if "Fin" in df_final.columns:
            n_pass = int((df_final["Fin"].notna() & (df_final["Fin"] > f2_fin)).sum())
            diag.append((f"Fin > {f2_fin:.1f}", n_pass, n_tot))
        if "Guru Net" in df_final.columns:
            n_pass = int((df_final["Guru Net"].notna() & (df_final["Guru Net"] > f2_guru)).sum())
            diag.append((f"Guru Net > {f2_guru:.0f}", n_pass, n_tot))
        if "Beta" in df_final.columns:
            n_pass = int((df_final["Beta"].notna() & (df_final["Beta"] >= f2_beta)).sum())
            diag.append((f"Beta ≥ {f2_beta:.2f}", n_pass, n_tot))
        if "Alpha %" in df_final.columns:
            n_pass = int((df_final["Alpha %"].notna() & (df_final["Alpha %"] > f2_alpha_pct)).sum())
            diag.append((f"Alpha % > {f2_alpha_pct:.1f}", n_pass, n_tot))
        if "Alpha Percentile" in df_final.columns:
            n_pass = int((df_final["Alpha Percentile"].notna() &
                          (df_final["Alpha Percentile"] >= f2_alpha_pctile)).sum())
            diag.append((f"Alpha Percentile ≥ {f2_alpha_pctile:.0f}",
                         n_pass, n_tot))
        if "R²" in df_final.columns:
            n_pass = int((df_final["R²"].notna() & (df_final["R²"] >= f2_r2)).sum())
            diag.append((f"R² ≥ {f2_r2:.2f}", n_pass, n_tot))
        diag_df = pd.DataFrame(diag, columns=["Criterion", "Passing", "Total"])
        diag_df["Pass %"] = (diag_df["Passing"] / diag_df["Total"].replace(0, np.nan) * 100).round(1)
        st.dataframe(diag_df, use_container_width=True, hide_index=True)
        if not diag_df.empty:
            # Find the tightest criterion
            if diag_df["Pass %"].notna().any():
                min_idx = diag_df["Pass %"].idxmin()
                tight = diag_df.loc[min_idx]
                st.caption(f"💡 **Bottleneck**: `{tight['Criterion']}` — only "
                           f"{tight['Passing']}/{tight['Total']} ({tight['Pass %']:.1f}%) "
                           f"stocks pass this gate. Try loosening this slider first.")
            st.caption("If every criterion passes a few stocks individually but the intersection "
                       "is empty, the criteria are too tight together. Loosen the weakest one first.")
    else:
        st.success(
            f"✅ **{len(filter2_df)} stocks** passed ALL Filter 2 criteria: "
            f"Tech>{f2_tech:.1f} · Fin>{f2_fin:.1f} · Guru>{f2_guru:.0f} · "
            f"β≥{f2_beta:.2f} · α%>{f2_alpha_pct:.1f} · αPct≥{f2_alpha_pctile:.0f} · "
            f"R²≥{f2_r2:.2f}"
        )
        f2_disp = filter2_df.copy()
        f2_disp["Ticker"] = f2_disp["YFTicker"].str.replace(r"\.(NS|BO)$", "", regex=True)
        show_cols = [c for c in avail_cols if c in f2_disp.columns]
        # Additional detail columns if present
        extra_cols = [c for c in ["N Obs"] if c in f2_disp.columns]
        show_cols_full = show_cols + extra_cols
        st.dataframe(f2_disp[show_cols_full], use_container_width=True, height=520)

    # ═══════════════════════════════════════════════════════════
    # FILTER 1 (SECONDARY) — Original strict criteria in expander
    # ═══════════════════════════════════════════════════════════
    with st.expander("🎯 Filter 1 (original strict): "
                     "STRONG BUY · Guru Net>20 · Alpha Score>8 · Fin>8", expanded=False):
        st.caption("Original strict consensus filter — Signal = STRONG BUY AND "
                    "Guru Net > 20 AND Alpha Score > 8 AND Fin > 8.")
        f1a, f1b, f1c, f1d = st.columns(4)
        with f1a:
            strict_signal = st.selectbox("Signal", ["STRONG BUY", "BUY", "HOLD"],
                                          index=0, key="sf_signal")
        with f1b:
            strict_guru = st.slider("Guru Net >", -100.0, 100.0, 20.0, 1.0, key="sf_guru")
        with f1c:
            strict_alpha = st.slider("Alpha Score >", 0.0, 10.0, 8.0, 0.1, key="sf_alpha")
        with f1d:
            strict_fin = st.slider("Fin >", 0.0, 10.0, 8.0, 0.1, key="sf_fin")

        strict_df = apply_strict_filter(
            df_final, signal=strict_signal,
            min_guru_net=strict_guru,
            min_alpha_score=strict_alpha, min_fin=strict_fin,
        )
        if strict_df.empty:
            st.warning("No stocks passed Filter 1. Loosen criteria above.")
        else:
            st.success(f"✅ **{len(strict_df)} stocks** passed Filter 1")
            strict_disp = strict_df.copy()
            strict_disp["Ticker"] = strict_disp["YFTicker"].str.replace(r"\.(NS|BO)$", "", regex=True)
            show_cols1 = [c for c in avail_cols if c in strict_disp.columns]
            st.dataframe(strict_disp[show_cols1], use_container_width=True, height=400)

    # ═══════════════════════════════════════════════════════════
    # FULL STAGE-2 RESULTS (unfiltered)
    # ═══════════════════════════════════════════════════════════
    with st.expander(f"📋 Full Stage 2 Results — {len(df_final)} stocks (no filter)",
                      expanded=False):
        st.caption("All stocks from Stage 2 — sort, search, and inspect freely. "
                   "The filter tables above are applied on top of this data.")
        st.dataframe(df_disp[avail_cols], use_container_width=True, height=560)

# ═══ MAIN APP ═══
def main():
    with st.sidebar:
        st.markdown('<div class="page-title">📈 Stock Signal Pro</div>', unsafe_allow_html=True)
        theme_toggle_button()
        st.markdown("---")
        df_uni = uni()
        st.caption(f"Universe: {len(df_uni):,} symbols · {st.session_state.get('_src', '')}")

        if "tkr_search" not in st.session_state:
            st.session_state.tkr_search = "RELIANCE.NS"

        q_raw = st.text_input("Search ticker", value="",
                              placeholder="e.g. RELIANCE, TCS, INFY",
                              key="tkr_query")
        q_eff = q_raw.strip() if q_raw and q_raw.strip() else st.session_state.tkr_search

        matches = search_uni(q_eff, df_uni, lim=20)
        if len(matches) > 0:
            opts = [f"{r['YFTicker']} · {r['Name'][:35]}" for _, r in matches.iterrows()]
            cur = st.session_state.tkr_search
            default_idx = 0
            for i, o in enumerate(opts):
                if o.startswith(cur + " "):
                    default_idx = i; break
            sel = st.selectbox("Select", opts, index=default_idx,
                               key=f"tkr_sel_{q_eff}")
            if sel:
                st.session_state.tkr_search = sel.split(" · ")[0]
        else:
            st.info(f"No matches for '{q_eff}'.")

        st.markdown("---")
        st.markdown("**Timeframe**")
        tf_sel = tfs("main")

    st.markdown('<div class="page-title">📈 Stock Signal Pro · v6</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">91 strategies · 22 Gurus · Master Chart · '
                'Filter 2: Tech>8 + Fin>8 + Guru>20 + Beta≥1 + Alpha%>5 + AlphaPct≥80 + R²≥0.4</div>',
                unsafe_allow_html=True)

    render_ticker_tape()
    render_global_marquee()

    tkr = st.session_state.get("tkr_search", "").strip()
    if not tkr:
        st.info("Search for a ticker in the sidebar to begin.")
        return

    with st.spinner(f"Loading {tkr} · {tf_sel}..."):
        raw, resolved = load_tfd(tkr, tf_sel)
    if raw is None or raw.empty or len(raw) < 30:
        st.error(f"Could not load sufficient data for {tkr}")
        return

    dfi = add_ind(raw)
    df = add_master(dfi)

    # ── Preload 2Y history FIRST so fundamentals get real Momentum12M/Volatility ──
    with st.spinner("Loading 2Y history + computing alpha/beta vs Nifty 50..."):
        raw_2y, _ = load_yf(resolved, "2y")
        fund = fetch_fundamentals(resolved, price_df=raw_2y if raw_2y is not None else raw)
        ab = compute_alpha_beta(raw_2y) if raw_2y is not None else None

    df_ind = df.copy()
    if fund:
        for k, v in fund.items(): df_ind[k] = v

    # ── 8 tabs — Master Chart is first ──
    tabs = st.tabs(["⭐ Master Chart", "📊 Overview", "📅 Period Consensus",
                     "⚖️ Alpha/Beta", "📋 89 Strategies", "🏆 22 Guru",
                     "📈 Charts", "🔍 Scanner"])
    with tabs[0]: render_master_chart(df, resolved)
    with tabs[1]: render_overview(df, fund, ab)
    with tabs[2]: render_period_consensus(resolved)
    with tabs[3]: render_alpha_beta(raw_2y, ab, df_ind)
    with tabs[4]: render_strategies(df, fund)
    with tabs[5]: render_guru(df, fund)
    with tabs[6]: render_charts(df)
    with tabs[7]: render_scanner()

if __name__ == "__main__":
    main()

# end of part 5

# ════════════════════════════════════════════════════════════════════════
# EOF SENTINEL — if you can read this line, the file is complete.
# If the file ends before this marker, the export pipeline truncated it.
# ════════════════════════════════════════════════════════════════════════
_EOF_SENTINEL = True
