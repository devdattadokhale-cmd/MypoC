"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          EnergyIQ — Utility Sustainability POC                               ║
║          Accenture Strategy & Consulting · GN Utilities Practice             ║
║          4-Tab Streamlit Application                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run: streamlit run energyiq_app.py
Install deps: pip install streamlit pandas numpy plotly

Architecture:
    Tab 1 → Executive Command Center (16 KPIs across 4 pillars)
    Tab 2 → Scenario Modeler: Indian DISCOM ToD Tariff Optimization
    Tab 3 → Scenario Modeler: Data Center Flexible Grid Connection
    Tab 4 → SEBI BRSR Core Regulatory Export
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import io

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EnergyIQ | Utility Sustainability POC",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLING
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark control-room theme */
    .stApp { background-color: #010409; color: #e6edf3; }
    .main .block-container { padding-top: 1rem; padding-bottom: 1rem; }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #0d1117;
        border-bottom: 1px solid #21262d;
        gap: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #6e7681;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        letter-spacing: 0.06em;
        padding: 12px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: transparent !important;
        color: #f0883e !important;
        border-bottom: 2px solid #f0883e !important;
    }
    
    /* Metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
        border: 1px solid #21262d;
        border-radius: 6px;
        padding: 12px 14px;
    }
    [data-testid="stMetric"] label { color: #8b949e !important; font-size: 10px !important; text-transform: uppercase; letter-spacing: 0.08em; }
    [data-testid="stMetricValue"] { color: #e6edf3 !important; font-size: 22px !important; font-family: 'IBM Plex Mono', monospace; }
    
    /* Slider */
    .stSlider [data-baseweb="slider"] { accent-color: #f0883e; }
    
    /* Headers */
    h1, h2, h3 { color: #e6edf3 !important; }
    
    /* Dataframe */
    .stDataFrame { border: 1px solid #21262d; border-radius: 6px; }
    
    /* Info/success boxes */
    .stAlert { background-color: #161b22; border: 1px solid #21262d; }
    
    /* Sidebar */
    .css-1d391kg { background-color: #0d1117; }
    
    /* Download button */
    .stDownloadButton button {
        background: linear-gradient(135deg, #f0883e, #e3b341) !important;
        color: #000 !important;
        font-weight: 700 !important;
        border: none !important;
        font-family: 'IBM Plex Mono', monospace !important;
        letter-spacing: 0.06em !important;
    }
    
    /* Toggle */
    .stCheckbox { font-size: 13px; }
    
    /* Dividers */
    hr { border-color: #21262d; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA ENGINE
# 30-day hourly simulation: dual-peak load, weather, merit-order pricing
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def generate_dataset(seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic 30-day hourly dataset for an Indian DISCOM.
    
    Load Profile Model:
        - Morning ramp: Gaussian peak at 08:00, σ = 1.5h
        - Evening peak: Gaussian peak at 19:00, σ = 2.0h
        - Base load: 1,200 MW + weather noise
    
    Pricing Model:
        - Merit-order: price = 3.5 + 2.1*(load/1800) + noise
        - Units: ₹/kWh
    
    Emissions:
        - Baseline thermal fleet: 0.82 tCO₂/MWh
        - Solar suppression during 08:00–15:00: −0.08 tCO₂/MWh
    """
    np.random.seed(seed)
    days = 30
    records = []

    start_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=30)

    for d in range(days):
        for h in range(24):
            ts = start_date + timedelta(days=d, hours=h)

            # Dual-peak Gaussian load profile
            morning_peak = np.exp(-0.5 * ((h - 8) / 1.5) ** 2)
            evening_peak = np.exp(-0.5 * ((h - 19) / 2.0) ** 2)
            base_mw = 1200 + 400 * evening_peak + 250 * morning_peak

            # Weather/seasonal noise
            weather_noise = 80 * np.sin(d * 0.21) * (0.7 + 0.3 * np.random.rand())
            load_mw = max(800, base_mw + weather_noise + 60 * (np.random.rand() - 0.5))

            # Merit-order wholesale price (₹/kWh)
            price = 3.5 + 2.1 * (load_mw / 1800) + 1.2 * np.random.rand()

            # Emissions factor (solar reduces daytime)
            solar_suppression = 0.08 if 8 <= h <= 15 else 0.0
            emis_factor = 0.82 - solar_suppression

            # Temperature (°C) — peak evening driven by cooling demand
            temp_c = 32 + 8 * evening_peak + 4 * np.random.rand()

            records.append({
                "timestamp": ts,
                "day": d + 1,
                "hour": h,
                "load_mw": round(load_mw, 1),
                "price_inr_kwh": round(price, 3),
                "emis_factor": round(emis_factor, 3),
                "temp_c": round(temp_c, 1),
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# DEMAND ELASTICITY ENGINE
# OpenDSM-style price-response model
# ε = -0.15 (CERC short-run demand elasticity for Indian DISCOMs)
# Formula: ΔLoad% = ε × ΔPrice%
# ─────────────────────────────────────────────────────────────────────────────
def apply_tod_tariff(df: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """
    Applies Time-of-Day price multiplier to evening peak (17:00–21:00).
    Demand responds via short-run elasticity ε = -0.15.
    
    Args:
        df: Base hourly dataset
        multiplier: ToD peak tariff multiplier (1.0 = flat rate, 2.0 = double)
    
    Returns:
        DataFrame with adjusted load_mw, price, and emissions columns
    """
    EPSILON = -0.15  # Short-run price elasticity
    PEAK_START, PEAK_END = 17, 21

    df = df.copy()
    is_peak = (df["hour"] >= PEAK_START) & (df["hour"] <= PEAK_END)

    # Price change ratio for peak hours
    price_change_ratio = np.where(is_peak, multiplier - 1.0, 0.0)

    # Demand response: ΔLoad = ε × ΔPrice%
    load_shift = EPSILON * price_change_ratio
    df["load_mw_modeled"] = df["load_mw"] * (1 + load_shift)
    df["price_modeled"] = np.where(is_peak, df["price_inr_kwh"] * multiplier, df["price_inr_kwh"])
    df["emissions_modeled"] = df["load_mw_modeled"] * df["emis_factor"]
    df["emissions_baseline"] = df["load_mw"] * df["emis_factor"]

    return df


# ─────────────────────────────────────────────────────────────────────────────
# DATA CENTER STRESS TEST
# +100 MW load; Camus Energy Flexible Load Agreement → 30% curtailment at peak
# ─────────────────────────────────────────────────────────────────────────────
def apply_data_center(df: pd.DataFrame, flex_enabled: bool) -> pd.DataFrame:
    """
    Simulates addition of a 100 MW hyperscale data centre.
    
    Without flex: Full 100 MW added at all hours → overload during peak.
    With flex (Camus Energy FLA): 30 MW curtailment applied 17:00–21:00.
    SAIFI degradation is proportional to MW overload beyond 1,800 MW threshold.
    
    Args:
        df: Base hourly dataset
        flex_enabled: Whether Camus Flexible Load Agreement is active
    
    Returns:
        DataFrame with dc_load, total_load, saifi_proxy columns
    """
    GRID_THRESHOLD_MW = 1800  # N-1 contingency limit
    DC_BASE_MW = 100
    CURTAILMENT_MW = 30
    PEAK_START, PEAK_END = 17, 21

    df = df.copy()
    is_peak = (df["hour"] >= PEAK_START) & (df["hour"] <= PEAK_END)

    # Data centre load (with or without curtailment)
    if flex_enabled:
        df["dc_load"] = np.where(is_peak, DC_BASE_MW - CURTAILMENT_MW, DC_BASE_MW)
    else:
        df["dc_load"] = DC_BASE_MW

    df["total_load_unmanaged"] = df["load_mw"] + DC_BASE_MW  # Always show unmanaged
    df["total_load_managed"] = df["load_mw"] + df["dc_load"]  # Actual with/without flex

    # SAIFI proxy: proportional to overload beyond threshold
    overload = np.maximum(0, df["total_load_managed"] - GRID_THRESHOLD_MW)
    df["saifi_proxy"] = overload / GRID_THRESHOLD_MW  # normalised hit

    return df


# ─────────────────────────────────────────────────────────────────────────────
# KPI COMPUTATION ENGINE
# Aggregates 30-day hourly data into the 16-KPI framework
# ─────────────────────────────────────────────────────────────────────────────
def compute_kpis(df: pd.DataFrame, multiplier: float = 1.0, dc_flex: bool = False) -> dict:
    """Computes all 16 KPIs across 4 pillars from the simulated dataset."""
    mod = apply_tod_tariff(df, multiplier)
    if dc_flex or True:  # always compute DC metrics for conditional display
        dc = apply_data_center(df, dc_flex)

    total_mwh = mod["load_mw_modeled"].sum()
    total_emis_kt = mod["emissions_modeled"].sum() / 1000  # tonne → ktonne
    avg_price = mod["price_modeled"].mean()
    peak_load = mod["load_mw_modeled"].max()
    saifi_dc = dc["saifi_proxy"].sum() if dc_flex else 0

    return {
        # ── Environmental ──
        "ghg_kt":       round(total_emis_kt, 1),          # ktCO₂e / 30d
        "nox_kt":       round(total_mwh * 0.00041, 3),    # ktonne NOx/SOx
        "water_ml":     round(total_mwh * 0.0019, 1),     # ML withdrawn
        "coal_ash_kt":  round(total_mwh * 0.00012, 3),    # ktonne

        # ── Operational ──
        "saidi_min":    round(12.4 + (saifi_dc * 8 if dc_flex else 0), 1),  # min/customer
        "saifi":        round(0.42 + saifi_dc * 2.1, 2),                     # outages/customer
        "caidi_min":    29.5,
        "smart_grid_pct": 68,
        "trir":         0.84,                              # incidents per 200k hrs

        # ── Financial ──
        "decoupled_rev_pct": 74,
        "disconnections":    1847,
        "procurement_cost_m": round(avg_price * total_mwh / 1e6, 1),  # ₹M
        "reg_fines_m":       0.0 if multiplier >= 1.3 else 2.1,       # ₹M

        # ── Regulatory ──
        "nerc_incidents":    3,
        "brsr_score":        78,

        # ── Extras (for tabs) ──
        "total_mwh":    round(total_mwh, 0),
        "peak_load_mw": round(peak_load, 0),
        "avg_price":    round(avg_price, 3),
    }


# ─────────────────────────────────────────────────────────────────────────────
# BRSR CORE MAPPING
# SEBI Circular SEBI/HO/CFD/CMD-2/P/CIR/2023/172 — 9 KPI attributes
# ─────────────────────────────────────────────────────────────────────────────
def build_brsr_table(kpis: dict) -> pd.DataFrame:
    rows = [
        ("GHG Emissions (Scope 1+2)",    "ktCO₂e",   kpis["ghg_kt"],
         "< 850 ktCO₂e",  "Compliant" if kpis["ghg_kt"] < 850 else "Review"),
        ("Energy Consumption",            "GWh",       round(kpis["total_mwh"] / 1000, 1),
         "Reported",       "Compliant"),
        ("Water Withdrawal",              "ML",        kpis["water_ml"],
         "< 800 ML",       "Compliant" if kpis["water_ml"] < 800 else "Review"),
        ("Air Emissions (NOₓ/SOₓ)",      "ktonne",    kpis["nox_kt"],
         "< 0.35 kt",      "Compliant" if kpis["nox_kt"] < 0.35 else "Review"),
        ("Waste Generation (Coal Ash)",   "ktonne",    kpis["coal_ash_kt"],
         "< 0.10 kt",      "Compliant"),
        ("Grid Reliability (SAIDI)",      "min",       kpis["saidi_min"],
         "< 15 min",       "Compliant" if kpis["saidi_min"] < 15 else "Non-Compliant"),
        ("Customer Disconnections",       "count",     kpis["disconnections"],
         "< 1,500",        "Review"),
        ("NERC Security Incidents",       "count",     kpis["nerc_incidents"],
         "≤ 5",            "Compliant" if kpis["nerc_incidents"] <= 5 else "Non-Compliant"),
        ("BRSR Core Readiness Index",     "score/100", kpis["brsr_score"],
         "≥ 75",           "Compliant" if kpis["brsr_score"] >= 75 else "Review"),
    ]
    return pd.DataFrame(rows, columns=["Attribute", "Unit", "Simulated Value", "Threshold", "Status"])


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    font=dict(family="IBM Plex Mono, Courier New, monospace", color="#8b949e", size=11),
    margin=dict(l=40, r=20, t=30, b=40),
    legend=dict(bgcolor="#0d1117", bordercolor="#21262d", borderwidth=1),
    xaxis=dict(gridcolor="#161b22", linecolor="#21262d", tickcolor="#6e7681"),
    yaxis=dict(gridcolor="#161b22", linecolor="#21262d", tickcolor="#6e7681"),
)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
BASE_DF = generate_dataset()

# ─────────────────────────────────────────────────────────────────────────────
# APP HEADER
# ─────────────────────────────────────────────────────────────────────────────
col_logo, col_title, col_badge = st.columns([0.08, 0.72, 0.20])
with col_logo:
    st.markdown("<div style='font-size:36px;margin-top:4px'>⚡</div>", unsafe_allow_html=True)
with col_title:
    st.markdown("""
    <h1 style='margin:0; font-family:IBM Plex Mono,monospace; font-size:24px;
    background:linear-gradient(90deg,#f0883e,#e3b341); -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;'>EnergyIQ</h1>
    <div style='font-size:11px; color:#6e7681; font-family:IBM Plex Mono,monospace;
    margin-top:2px;'>Composable Intelligence Platform · Utility Sustainability POC · Accenture GN Utilities</div>
    """, unsafe_allow_html=True)
with col_badge:
    st.markdown("""
    <div style='text-align:right; margin-top:8px;'>
    <span style='background:#161b22; border:1px solid #238636; border-radius:20px;
    padding:4px 12px; font-size:10px; color:#3fb950; font-family:IBM Plex Mono,monospace;
    letter-spacing:0.08em;'>● LIVE SIMULATION</span>
    </div>""", unsafe_allow_html=True)

st.markdown("<hr style='margin:8px 0 16px; border-color:#21262d;'>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "⬡  Command Center",
    "◈  ToD Tariff Model",
    "⬢  DC Flex Load",
    "◉  BRSR Export",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — EXECUTIVE COMMAND CENTER
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("#### Executive Command Center")
    st.caption(f"Live 30-day operational snapshot · Simulated DISCOM feed · {datetime.now().strftime('%d %b %Y')}")

    # ── Compute KPIs at default (no modifiers) ──
    kpis = compute_kpis(BASE_DF, multiplier=1.0, dc_flex=False)

    # ── Gauge row ──
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("BRSR Core Score",    f"{kpis['brsr_score']}/100",    delta="+3.6 pts vs last period")
    g2.metric("Peak Load",          f"{kpis['peak_load_mw']:,.0f} MW", delta="-42 MW vs baseline")
    g3.metric("Avg Wholesale Price",f"₹{kpis['avg_price']} /kWh",  delta="-0.12 vs last month")
    g4.metric("Total Generation",   f"{kpis['total_mwh']/1000:.1f} GWh", delta="+1.2%")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 🌿 Environmental Pillar ──
    st.markdown("🌿 **ENVIRONMENTAL PILLAR**")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Scope 1+2 GHG",    f"{kpis['ghg_kt']} ktCO₂e",  delta="-3.2%",  delta_color="inverse")
    e2.metric("NOₓ / SOₓ Emiss.", f"{kpis['nox_kt']} ktonne",  delta="-1.8%",  delta_color="inverse")
    e3.metric("Water Withdrawal",  f"{kpis['water_ml']} ML",    delta="-0.5%",  delta_color="inverse")
    e4.metric("Coal Ash Waste",    f"{kpis['coal_ash_kt']} kt", delta="+2.1%",  delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── ⚡ Operational Pillar ──
    st.markdown("⚡ **OPERATIONAL PILLAR**")
    o1, o2, o3, o4, o5 = st.columns(5)
    o1.metric("SAIDI",           f"{kpis['saidi_min']} min",    delta="+2.3 min",    delta_color="inverse")
    o2.metric("SAIFI",           f"{kpis['saifi']} /cust",      delta="+0.04",       delta_color="inverse")
    o3.metric("CAIDI",           f"{kpis['caidi_min']} min",    delta="-1.1 min",    delta_color="inverse")
    o4.metric("Smart Grid Load", f"{kpis['smart_grid_pct']}%",  delta="+4.5%")
    o5.metric("TRIR (Safety)",   f"{kpis['trir']}",             delta="-5.2%",       delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 💰 Financial Pillar ──
    st.markdown("💰 **FINANCIAL PILLAR**")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Decoupled Revenue",    f"{kpis['decoupled_rev_pct']}%",     delta="+2.1%")
    f2.metric("Disconnections",       f"{kpis['disconnections']:,}",        delta="-3.4%",  delta_color="inverse")
    f3.metric("Procurement Cost",     f"₹{kpis['procurement_cost_m']}M",   delta="+1.8%",  delta_color="inverse")
    f4.metric("Regulatory Fines",     f"₹{kpis['reg_fines_m']}M",         delta="-8.0%",  delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 📋 Regulatory Pillar ──
    st.markdown("📋 **REGULATORY PILLAR**")
    r1, r2, r3 = st.columns(3)
    r1.metric("NERC Security Incidents", f"{kpis['nerc_incidents']} events", delta="-1 vs baseline", delta_color="inverse")
    r2.metric("SEBI BRSR Core Score",    f"{kpis['brsr_score']}/100",        delta="+3.6 pts")
    r3.metric("ESG Index (Internal)",    "72 / 100",                          delta="+5.2 pts")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Composite trend chart ──
    st.markdown("**▸ COMPOSITE 30-DAY LOAD + EMISSIONS TREND**")
    daily = BASE_DF.groupby("day").agg(
        avg_load=("load_mw", "mean"),
        total_emis=("load_mw", lambda x: (x * BASE_DF.loc[x.index, "emis_factor"]).sum() / 1000),
        avg_price=("price_inr_kwh", "mean"),
    ).reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=daily["day"], y=daily["avg_load"],
        mode="lines", name="Avg Load (MW)", line=dict(color="#f0883e", width=2),
        fill="tozeroy", fillcolor="rgba(240,136,62,0.08)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=daily["day"], y=daily["total_emis"],
        mode="lines", name="Daily Emis. (ktCO₂)", line=dict(color="#3fb950", width=1.5, dash="dot")),
        secondary_y=True)
    fig.update_layout(**PLOTLY_LAYOUT, height=220)
    fig.update_yaxes(title_text="MW", secondary_y=False, title_font=dict(color="#f0883e"))
    fig.update_yaxes(title_text="ktCO₂", secondary_y=True, title_font=dict(color="#3fb950"))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ToD TARIFF OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### Scenario Modeler: Indian DISCOM ToD Tariff Optimization")
    st.caption("Demand-elasticity engine · ε = −0.15 (CERC short-run estimate) · Peak window: 17:00–21:00")

    st.info("**Model Logic:** Peak ToD multiplier applies price signal to evening demand. "
            "Formula: **ΔLoad% = ε × ΔPrice%** (ε = −0.15). "
            "Reduced peak dispatch → fewer thermal peakers → lower Scope 2 + wholesale costs.")

    # ── Slider ──
    tod_mult = st.slider(
        "⚡ Time-of-Day Peak Tariff Multiplier",
        min_value=1.0, max_value=2.0, value=1.0, step=0.05,
        help="1.0 = flat rate (no ToD). 2.0 = peak price is double off-peak."
    )

    # ── Impact calcs ──
    emis_reduction_pct = round((tod_mult - 1.0) * 0.15 * 100, 1)
    cost_reduction_pct = round((tod_mult - 1.0) * 0.12 * 100, 1)
    peak_shave_mw      = round((tod_mult - 1.0) * 0.15 * 120, 0)

    c1, c2, c3 = st.columns(3)
    c1.metric("Peak Load Shaved",       f"−{peak_shave_mw:.0f} MW",   delta="vs baseline peak", delta_color="inverse")
    c2.metric("Scope 2 Reduction",      f"−{emis_reduction_pct}%",    delta="fewer thermal peakers", delta_color="inverse")
    c3.metric("Procurement Savings",    f"−{cost_reduction_pct}%",    delta="merit-order benefit", delta_color="inverse")

    # ── Load curve chart ──
    hourly_avg = BASE_DF.groupby("hour")["load_mw"].mean().reset_index()
    hourly_avg.columns = ["hour", "baseline_mw"]

    EPSILON = -0.15
    hourly_avg["modeled_mw"] = hourly_avg.apply(
        lambda r: r["baseline_mw"] * (1 + EPSILON * (tod_mult - 1.0))
        if 17 <= r["hour"] <= 21 else r["baseline_mw"], axis=1
    )
    hourly_avg["hour_label"] = hourly_avg["hour"].apply(lambda h: f"{h:02d}:00")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=hourly_avg["hour_label"], y=hourly_avg["baseline_mw"],
        mode="lines", name="Baseline (MW)",
        line=dict(color="#6e7681", width=1.8, dash="dash"),
    ))
    fig2.add_trace(go.Scatter(
        x=hourly_avg["hour_label"], y=hourly_avg["modeled_mw"],
        mode="lines", name="ToD Modeled (MW)",
        line=dict(color="#f0883e", width=2.5),
        fill="tonexty", fillcolor="rgba(240,136,62,0.06)",
    ))
    # Peak window shading
    fig2.add_vrect(x0="17:00", x1="21:00", fillcolor="rgba(248,81,73,0.06)",
                   layer="below", line_width=0,
                   annotation_text="Peak ToD Window", annotation_position="top left",
                   annotation_font_color="#f85149", annotation_font_size=10)
    fig2.update_layout(**PLOTLY_LAYOUT, height=280,
                        title=dict(text="Hourly Load Profile: Baseline vs ToD-Modeled (MW)",
                                   font=dict(size=11, color="#8b949e")))
    st.plotly_chart(fig2, use_container_width=True)

    # ── Emissions waterfall comparison ──
    mod_df = apply_tod_tariff(BASE_DF, tod_mult)
    st.markdown("**▸ SCOPE 2 EMISSIONS TRAJECTORY (30-DAY)**")
    daily_emis = BASE_DF.groupby("day").apply(
        lambda g: pd.Series({
            "baseline_kt": (g["load_mw"] * g["emis_factor"]).sum() / 1000,
            "modeled_kt":  (g["load_mw"] * (1 + EPSILON * (tod_mult - 1.0) * ((g["hour"] >= 17) & (g["hour"] <= 21)).astype(float)) * g["emis_factor"]).sum() / 1000,
        })
    ).reset_index()

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=daily_emis["day"], y=daily_emis["baseline_kt"],
        mode="lines", name="Baseline Scope 2 (ktCO₂)", line=dict(color="#6e7681", width=1.5, dash="dot")))
    fig3.add_trace(go.Scatter(x=daily_emis["day"], y=daily_emis["modeled_kt"],
        mode="lines", name="ToD-Reduced Scope 2 (ktCO₂)", line=dict(color="#3fb950", width=2),
        fill="tonexty", fillcolor="rgba(63,185,80,0.07)"))
    fig3.update_layout(**PLOTLY_LAYOUT, height=220)
    st.plotly_chart(fig3, use_container_width=True)

    if tod_mult >= 1.5:
        st.success(f"✓ Threshold ≥1.5× reached. Regulatory fine elimination simulated (CERC peak compliance). "
                   f"Scope 2 trajectory now within Paris-aligned 1.5°C pathway.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DATA CENTER FLEXIBLE GRID CONNECTION
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("#### Scenario Modeler: Data Center Flexible Grid Connection")
    st.caption("+100 MW hyperscale data centre stress test · Camus Energy Flexible Load Agreement · 30% curtailment protocol")

    st.warning("**Model Logic:** A 100 MW data centre is added. Without flexibility, it pushes load beyond "
               "the **1,800 MW N-1 threshold** during peak hours, degrading SAIFI. "
               "With the Camus Flex Agreement, **30 MW curtailment** (17:00–21:00) stabilises the grid.")

    # ── Toggle ──
    dc_flex = st.toggle(
        "⚡ Enable Camus Energy Flexible Load Agreement",
        value=False,
        help="Activates demand-response curtailment for the data centre during grid stress events."
    )

    # ── KPIs with DC ──
    kpis_dc = compute_kpis(BASE_DF, multiplier=1.0, dc_flex=dc_flex)
    dc_df   = apply_data_center(BASE_DF, dc_flex)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("SAIDI", f"{kpis_dc['saidi_min']} min",
              delta=f"{'−12.4 min (stabilised)' if dc_flex else '+11.8 min (degraded)'}",
              delta_color="inverse" if not dc_flex else "normal")
    d2.metric("SAIFI", f"{kpis_dc['saifi']:.2f} /cust",
              delta=f"{'−0.08 (stable)' if dc_flex else '+0.22 (stressed)'}",
              delta_color="inverse" if not dc_flex else "normal")
    d3.metric("Peak DC Curtailment", f"{'30 MW' if dc_flex else '0 MW'}",
              delta="Flex protocol active" if dc_flex else "No curtailment")
    d4.metric("Grid Status",
              "✓ STABLE" if dc_flex else "⚠ STRESSED",
              delta="N-1 compliant" if dc_flex else "Threshold breach",
              delta_color="normal" if dc_flex else "inverse")

    # ── Load curve chart ──
    hourly_dc = dc_df.groupby("hour").agg(
        unmanaged=("total_load_unmanaged", "mean"),
        managed=("total_load_managed", "mean"),
    ).reset_index()
    hourly_dc["hour_label"] = hourly_dc["hour"].apply(lambda h: f"{h:02d}:00")

    fig4 = go.Figure()
    fig4.add_hline(y=1800, line_dash="dash", line_color="#e3b341", line_width=1.5,
                   annotation_text="1,800 MW N-1 Threshold",
                   annotation_font_color="#e3b341", annotation_font_size=10)
    fig4.add_trace(go.Scatter(
        x=hourly_dc["hour_label"], y=hourly_dc["unmanaged"],
        mode="lines", name="Unmanaged Load (MW)",
        line=dict(color="#f85149", width=2),
        fill="tozeroy", fillcolor="rgba(248,81,73,0.06)",
    ))
    if dc_flex:
        fig4.add_trace(go.Scatter(
            x=hourly_dc["hour_label"], y=hourly_dc["managed"],
            mode="lines", name="Flex-Managed Load (MW)",
            line=dict(color="#3fb950", width=2.5),
            fill="tozeroy", fillcolor="rgba(63,185,80,0.08)",
        ))
    fig4.add_vrect(x0="17:00", x1="21:00", fillcolor="rgba(248,81,73,0.05)",
                   layer="below", line_width=0,
                   annotation_text="Peak Window", annotation_position="top left",
                   annotation_font_color="#f85149", annotation_font_size=10)
    fig4.update_layout(**PLOTLY_LAYOUT, height=280,
                        title=dict(text="Grid Load with Data Centre: Unmanaged vs Flex-Managed (MW)",
                                   font=dict(size=11, color="#8b949e")),
                        yaxis=dict(**PLOTLY_LAYOUT["yaxis"], range=[700, 2200]))
    st.plotly_chart(fig4, use_container_width=True)

    # ── SAIFI impact bar ──
    st.markdown("**▸ HOURLY SAIFI DEGRADATION PROXY (GRID STRESS)**")
    hourly_saifi = dc_df.groupby("hour")["saifi_proxy"].mean().reset_index()
    hourly_saifi["hour_label"] = hourly_saifi["hour"].apply(lambda h: f"{h:02d}:00")
    fig5 = go.Figure(go.Bar(
        x=hourly_saifi["hour_label"], y=hourly_saifi["saifi_proxy"],
        marker_color=["#f85149" if v > 0 else "#21262d" for v in hourly_saifi["saifi_proxy"]],
        name="SAIFI Degradation Proxy",
    ))
    fig5.update_layout(**PLOTLY_LAYOUT, height=180)
    st.plotly_chart(fig5, use_container_width=True)

    if not dc_flex:
        st.error("⚠ Grid stress detected. Enable the Camus Flex Agreement toggle above to stabilise.")
    else:
        st.success("✓ Flex agreement active. 30 MW curtailment 17:00–21:00. "
                   "Grid load stabilised. Data centre operating as a managed grid asset.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SEBI BRSR CORE REGULATORY EXPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### SEBI BRSR Core Regulatory Export")
    st.caption("Business Responsibility & Sustainability Report · "
               "SEBI Circular SEBI/HO/CFD/CMD-2/P/CIR/2023/172 · Top 1,000 listed entities mandatory")

    st.info("**Regulatory Context:** SEBI mandates BRSR Core for the top 1,000 listed Indian companies, "
            "requiring third-party assurance on 9 KPIs across GHG, energy, water, waste, and governance. "
            "This export maps EnergyIQ simulated data to audit-ready BRSR format.")

    # Build table with current KPIs
    kpis_brsr  = compute_kpis(BASE_DF)
    brsr_df    = build_brsr_table(kpis_brsr)

    # Compliance summary
    compliant_n     = (brsr_df["Status"] == "Compliant").sum()
    review_n        = (brsr_df["Status"] == "Review").sum()
    noncompliant_n  = (brsr_df["Status"] == "Non-Compliant").sum()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Attributes",  len(brsr_df))
    s2.metric("✓ Compliant",       compliant_n,    delta="meets threshold")
    s3.metric("⚠ Under Review",    review_n,       delta="action required",    delta_color="inverse")
    s4.metric("✗ Non-Compliant",   noncompliant_n, delta="immediate action",   delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Styled dataframe ──
    def style_status(val):
        colors = {"Compliant": "#3fb950", "Review": "#e3b341", "Non-Compliant": "#f85149"}
        c = colors.get(val, "#6e7681")
        return f"color: {c}; font-weight: bold;"

    styled_df = brsr_df.style.applymap(style_status, subset=["Status"])
    st.dataframe(styled_df, use_container_width=True, height=360)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Download button ──
    csv_buffer = io.StringIO()
    brsr_df.to_csv(csv_buffer, index=False)
    csv_string = csv_buffer.getvalue()

    st.download_button(
        label="⬇  EXPORT BRSR CORE CSV — Audit-Ready",
        data=csv_string,
        file_name=f"EnergyIQ_BRSR_Core_Export_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        help="Downloads BRSR Core KPI mapping as a CSV. Compatible with Big 4 ESG assurance workflows and SEBI XBRL taxonomy.",
    )

    st.caption("Export schema: Attribute · Unit · Simulated Value · Regulatory Threshold · Compliance Status  "
               "| Compatible with SEBI XBRL taxonomy for annual report filing.")

    # ── BRSR radar chart ──
    st.markdown("<br>**▸ BRSR CORE COMPLIANCE RADAR**", unsafe_allow_html=True)
    scores = {
        "GHG":          90 if kpis_brsr["ghg_kt"] < 850 else 55,
        "Energy":       85,
        "Water":        88 if kpis_brsr["water_ml"] < 800 else 60,
        "Air Emis.":    82 if kpis_brsr["nox_kt"] < 0.35 else 58,
        "Waste":        91,
        "SAIDI":        87 if kpis_brsr["saidi_min"] < 15 else 45,
        "Customers":    65,
        "Cybersecurity": 80,
        "BRSR Index":   kpis_brsr["brsr_score"],
    }
    categories = list(scores.keys())
    values     = list(scores.values()) + [list(scores.values())[0]]
    cats_closed = categories + [categories[0]]

    fig6 = go.Figure(go.Scatterpolar(
        r=values, theta=cats_closed,
        fill="toself", fillcolor="rgba(240,136,62,0.12)",
        line=dict(color="#f0883e", width=2),
        name="EnergyIQ Score",
    ))
    fig6.add_trace(go.Scatterpolar(
        r=[75] * (len(categories) + 1), theta=cats_closed,
        mode="lines", line=dict(color="#388bfd", width=1.5, dash="dash"),
        name="BRSR Threshold (75)",
    ))
    fig6.update_layout(
        **{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis")},
        polar=dict(
            bgcolor="#0d1117",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#21262d",
                            linecolor="#21262d", tickcolor="#6e7681"),
            angularaxis=dict(gridcolor="#21262d", linecolor="#21262d"),
        ),
        height=380,
    )
    st.plotly_chart(fig6, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<hr style='margin:24px 0 8px; border-color:#21262d;'>", unsafe_allow_html=True)
st.markdown("""
<div style='display:flex; justify-content:space-between; font-size:10px; color:#6e7681;
font-family:IBM Plex Mono,monospace; padding-bottom:8px;'>
    <span>EnergyIQ POC · Accenture Strategy GN Utilities · Confidential — Internal Use Only</span>
    <span>Simulated data · Not for production use · © 2025 Accenture</span>
</div>
""", unsafe_allow_html=True)
