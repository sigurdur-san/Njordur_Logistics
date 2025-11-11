# app.py — Njörður Logistics — Margin Simulator (UI polished + robust logo)

import os
import base64
from io import BytesIO
from itertools import permutations
from mimetypes import guess_type
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from utils import (
    ensure_columns, compute_landed_costs, compute_break_even_freight,
    compute_margin_density_index, co2_estimate, save_user_config, load_user_config,
    default_emission_factors, default_cost_params, validate_positive, fmt_money, fmt_pct
)

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Njörður Logistics — Margin Simulator",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
STREAMLIT_DIR = APP_DIR / ".streamlit"
STREAMLIT_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# THEME FILE (Step 7)
# -----------------------------------------------------------------------------
cfg_path = STREAMLIT_DIR / "config.toml"
if not cfg_path.exists():
    cfg_path.write_text(
        '[theme]\n'
        'base="dark"\n'
        'primaryColor="#79C2C5"\n'
        'backgroundColor="#0E1117"\n'
        'secondaryBackgroundColor="#161A22"\n'
        'textColor="#E8E8EA"\n'
        'font="sans serif"\n'
    )

# -----------------------------------------------------------------------------
# Custom Njörður font (does NOT affect the logo image)
# -----------------------------------------------------------------------------
FONT_PATH = DATA_DIR / "Njordur.ttf"
if FONT_PATH.exists():
    font_base64 = base64.b64encode(FONT_PATH.read_bytes()).decode()
    st.markdown(f"""
    <style>
    @font-face {{
        font-family: 'Njordur';
        src: url('data:font/ttf;base64,{font_base64}') format('truetype');
        font-weight: 400;
        font-style: normal;
    }}
    html, body, [data-testid="stAppViewContainer"] {{
        font-family: 'Njordur', ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
    }}
    </style>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# THEME TOKENS & CSS (Step 1)
# -----------------------------------------------------------------------------
PRIMARY = "#0B3C49"     # Njörður deep teal
ACCENT  = "#79C2C5"     # light teal
WARN    = "#D97706"     # amber
OK      = "#059669"     # green
ERR     = "#DC2626"     # red
MUTED   = "#9CA3AF"     # gray-400
BG      = "#0E1117"
CARD_BG = "#161A22"
BORDER  = "rgba(255,255,255,0.08)"

st.markdown(f"""
<style>
:root {{
  --primary: {PRIMARY};
  --accent: {ACCENT};
  --warn: {WARN};
  --ok: {OK};
  --err: {ERR};
  --muted: {MUTED};
  --bg: {BG};
  --card: {CARD_BG};
  --border: {BORDER};
  --radius: 14px;
}}

.block-container {{ padding-top: 0.8rem; padding-bottom: 1.2rem; }}

[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, rgba(11,60,73,0.15) 0%, rgba(11,60,73,0.05) 100%);
  border-right: 1px solid var(--border);
}}

h1,h2,h3 {{ letter-spacing: 0.2px; }}

.section-title {{
  font-size: 0.85rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.12rem;
  color: var(--muted);
  margin: 0.5rem 0 0.25rem 0;
}}

.card {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 16px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.08);
}}

.card.tight {{ padding: 12px; }}

.metric {{
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 8px 12px;
  align-items: center;
}}
.metric .label {{
  grid-column: 1 / span 2;
  font-size: 0.78rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.08rem;
}}
.metric .value {{
  font-size: 1.6rem;
  font-weight: 700;
}}
.metric .delta {{
  justify-self: start;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.75rem;
  border: 1px solid var(--border);
}}
.delta.ok {{ color: var(--ok); }}
.delta.warn {{ color: var(--warn); }}
.delta.err {{ color: var(--err); }}

hr.divider {{
  border: none;
  border-top: 1px solid var(--border);
  margin: 12px 0;
}}

.stSelectbox label, .stNumberInput label, .stTextInput label {{
  font-size: 0.9rem !important;
  color: var(--muted) !important;
}}

.stButton>button {{
  border-radius: 10px;
  border: 1px solid var(--border);
  background: linear-gradient(180deg, rgba(121,194,197,0.12), rgba(121,194,197,0.06));
}}
.stButton>button:hover {{
  background: rgba(121,194,197,0.18);
  border-color: rgba(121,194,197,0.45);
}}

.dataframe tbody tr:hover {{ background: rgba(121,194,197,0.06); }}

/* narrow top spacing for centered header logo */
.header-wrap {{ margin-top: 8px; margin-bottom: 4px; }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Robust logo loader (PNG/SVG/WEBP) — fixes your error (and centers in header)
# -----------------------------------------------------------------------------
def load_logo_bytes() -> Tuple[Optional[bytes], Optional[str]]:
    candidates = [
        DATA_DIR / "njordur_logo.png",
        DATA_DIR / "njordur_logo.svg",
        DATA_DIR / "njordur_logo.webp",
        APP_DIR  / "njordur_logo.png",
        APP_DIR  / "njordur_logo.svg",
        APP_DIR  / "njordur_logo.webp",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p.read_bytes(), (guess_type(str(p))[0] or "image/png")
    return None, None

logo_bytes, logo_mime = load_logo_bytes()

# -----------------------------------------------------------------------------
# Helpers — metric card (Step 2) & container limiter
# -----------------------------------------------------------------------------
def metric_card(title: str, value: str, delta: Optional[str] = None,
                delta_state: Optional[str] = None, help_text: Optional[str] = None):
    """Reusable metric card."""
    klass = f"delta {delta_state}" if delta and delta_state in {"ok","warn","err"} else "delta"
    st.markdown('<div class="card tight">', unsafe_allow_html=True)
    if help_text:
        st.caption(help_text)
    st.markdown(f"""
        <div class="metric">
          <div class="label">{title}</div>
          <div class="value">{value}</div>
          <div class="{klass}">{delta or ""}</div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def compute_fcl_limiter(payload_kg: float, cube_m3: float,
                        unit_weight_kg: float, unit_volume_m3: float) -> dict:
    """Weight/volume binding check (used in Single-Product mode)."""
    if unit_weight_kg <= 0 or unit_volume_m3 <= 0 or payload_kg <= 0 or cube_m3 <= 0:
        return dict(limiter="unknown", units_by_weight=0, units_by_volume=0, binding_units=0,
                    other_headroom_abs=0.0, other_headroom_pct=0.0, note="Missing or zero unit/container parameters.")

    units_by_weight = int(payload_kg // unit_weight_kg)
    units_by_volume = int(cube_m3 // unit_volume_m3)

    if units_by_weight <= 0 and units_by_volume <= 0:
        return dict(limiter="none", units_by_weight=units_by_weight, units_by_volume=units_by_volume, binding_units=0,
                    other_headroom_abs=0.0, other_headroom_pct=0.0, note="Unit too heavy/large for this container.")

    if units_by_weight <= units_by_volume:
        binding_units = units_by_weight
        used_vol = binding_units * unit_volume_m3
        vol_headroom = max(cube_m3 - used_vol, 0.0)
        vol_headroom_pct = (vol_headroom / cube_m3) if cube_m3 > 0 else 0.0
        return dict(limiter="weight", units_by_weight=units_by_weight, units_by_volume=units_by_volume,
                    binding_units=binding_units, other_headroom_abs=vol_headroom,
                    other_headroom_pct=vol_headroom_pct, note="")
    else:
        binding_units = units_by_volume
        used_wt = binding_units * unit_weight_kg
        wt_headroom = max(payload_kg - used_wt, 0.0)
        wt_headroom_pct = (wt_headroom / payload_kg) if payload_kg > 0 else 0.0
        return dict(limiter="volume", units_by_weight=units_by_weight, units_by_volume=units_by_volume,
                    binding_units=binding_units, other_headroom_abs=wt_headroom,
                    other_headroom_pct=wt_headroom_pct, note="")

# -----------------------------------------------------------------------------
# STATE
# -----------------------------------------------------------------------------
if "product_df" not in st.session_state:
    st.session_state.product_df = None
if "config" not in st.session_state:
    st.session_state.config = {
        "emission_factors": default_emission_factors(),
        "cost_params": default_cost_params(),
        "currency": "EUR"
    }

# -----------------------------------------------------------------------------
# SIDEBAR (Step 3)
# -----------------------------------------------------------------------------
with st.sidebar:
    if logo_bytes:
        st.image(logo_bytes, use_container_width=True)
    st.markdown('<div class="section-title">Configuration</div>', unsafe_allow_html=True)
    currency = st.selectbox("Currency", ["EUR", "USD", "ISK", "GBP"],
                            index=["EUR", "USD", "ISK", "GBP"].index(st.session_state.config["currency"])
                            if st.session_state.config.get("currency") in ["EUR","USD","ISK","GBP"] else 0)
    st.session_state.config["currency"] = currency

    st.markdown('<div class="section-title">Emission Factors</div>', unsafe_allow_html=True)
    ef = st.session_state.config["emission_factors"]
    ef["sea_kgco2_per_ton_km"]  = st.number_input("Sea kgCO₂e per ton·km",  value=float(ef.get("sea_kgco2_per_ton_km", 0.01)), step=0.001, format="%.3f")
    ef["road_kgco2_per_ton_km"] = st.number_input("Road kgCO₂e per ton·km", value=float(ef.get("road_kgco2_per_ton_km", 0.07)), step=0.001, format="%.3f")
    ef["rail_kgco2_per_ton_km"] = st.number_input("Rail kgCO₂e per ton·km", value=float(ef.get("rail_kgco2_per_ton_km", 0.02)), step=0.001, format="%.3f")
    ef["air_kgco2_per_ton_km"]  = st.number_input("Air kgCO₂e per ton·km",  value=float(ef.get("air_kgco2_per_ton_km", 0.60)), step=0.01,  format="%.2f")
    ef["port_handling_kgco2_per_shipment"] = st.number_input("Port handling kgCO₂e/shipment", value=float(ef.get("port_handling_kgco2_per_shipment", 25.0)), step=1.0, format="%.0f")

    st.markdown('<div class="section-title">Freight/Cost Params</div>', unsafe_allow_html=True)
    cp = st.session_state.config["cost_params"]
    cp["insurance_rate_pct"] = st.number_input("Insurance rate (% of cargo value)", value=float(cp["insurance_rate_pct"]), step=0.05, format="%.2f")
    cp["port_handling_per_shipment"] = st.number_input(f"Inland/port handling per shipment ({currency})", value=float(cp["port_handling_per_shipment"]), step=1.0, format="%.2f")
    cp["customs_duty_pct"] = st.number_input("Customs duty (% of CIF value)", value=float(cp["customs_duty_pct"]), step=0.1, format="%.2f")
    cp["other_fees_per_unit"] = st.number_input(f"Other fees per unit ({currency})", value=float(cp["other_fees_per_unit"]), step=0.1, format="%.2f")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    colA, colB = st.columns(2)
    with colA:
        if st.button("💾 Save Config", use_container_width=True):
            save_user_config(st.session_state.config)
            st.toast("Saved.", icon="✅")
    with colB:
        if st.button("↩️ Reset", use_container_width=True):
            st.session_state.config = {
                "emission_factors": default_emission_factors(),
                "cost_params": default_cost_params(),
                "currency": "EUR",
            }
            st.toast("Reset.", icon="🧹")

# -----------------------------------------------------------------------------
# HEADER: centered logo + title (Step 4)
# -----------------------------------------------------------------------------
st.markdown('<div class="header-wrap">', unsafe_allow_html=True)
c0, c1, c2 = st.columns([1, 2, 1])
with c1:
    if logo_bytes:
        st.image(logo_bytes, use_container_width=False, width=160)
st.markdown("</div>", unsafe_allow_html=True)
st.markdown("<h1 style='text-align: center; margin-top: -0.4rem;'>Njörður Logistics — Margin Simulator</h1>", unsafe_allow_html=True)

# Top metric deck (placeholders wired if data exists)
total_margin = "—"; margin_delta = ""
mdi_value = "—"; mdi_delta = ""
breakeven_rate = "—"
co2e_estimate_text = "—"; co2e_delta = ""

if st.session_state.product_df is not None:
    try:
        results_tmp = compute_landed_costs(
            st.session_state.product_df.copy(),
            currency=st.session_state.config["currency"],
            cost_params=st.session_state.config["cost_params"]
        )
        results_tmp = co2_estimate(results_tmp, emission_factors=st.session_state.config["emission_factors"])
        mdi_tmp = compute_margin_density_index(results_tmp)

        total_margin_val = float(results_tmp.get("unit_margin", pd.Series([0.0])).sum())
        total_margin = fmt_money(total_margin_val, st.session_state.config["currency"])
        mdi_value = f"{fmt_money(float(np.nanmean(mdi_tmp)) if hasattr(mdi_tmp, '__iter__') else float(mdi_tmp), st.session_state.config['currency'])} / m³"
        breakeven_rate = f"{fmt_money(float(results_tmp.get('freight_per_shipment', pd.Series([0.0])).mean()), st.session_state.config['currency'])} / ctr"
        co2e_total = float(results_tmp.get("co2e_per_shipment", pd.Series([0.0])).sum())
        co2e_estimate_text = f"{co2e_total/1000:.1f} t CO₂e"
    except Exception:
        pass

m1, m2, m3, m4 = st.columns([1,1,1,1])
with m1: metric_card("Total Margin", total_margin, margin_delta or None, "ok" if margin_delta.startswith("+") else None, "After freight + duties")
with m2: metric_card("Margin Density Index", mdi_value, mdi_delta or None, "ok" if mdi_delta.startswith("+") else None, "Per cubic meter")
with m3: metric_card("Break-even Freight", breakeven_rate, None, None, "Container-level threshold")
with m4: metric_card("Shipment CO₂e", co2e_estimate_text, co2e_delta or None, "ok" if co2e_delta.startswith("−") else None, "Mode + distance weighted")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# WORKBENCH + RESULTS (Steps 5,6,9)
# -----------------------------------------------------------------------------
tabs = st.tabs(["📚 Library Mode", "📦 Single-Product Mode", "🧮 Quick Order"])

# ==============================================================================
# TAB 1: LIBRARY MODE
# ==============================================================================
with tabs[0]:
    st.caption("Upload a product sheet to compute landed costs, CO₂, break-even freight, and Margin Density Index (MDI).")

    st.markdown('<div class="section-title">Product Library</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("Required columns: **product_name, exw_cost, sell_price, unit_weight_kg, unit_volume_m3, units_per_shipment, shipment_mode, distance_km**. Optional: **freight_per_shipment**.")

    sample_path = DATA_DIR / "sample_product_library.csv"
    if sample_path.exists():
        st.download_button("⬇️ Sample CSV", data=sample_path.read_bytes(),
                           file_name="sample_product_library.csv", mime="text/csv")
    uploaded = st.file_uploader("Upload product library", type=["csv","xlsx"], label_visibility="collapsed")

    if uploaded is not None:
        df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        missing = ensure_columns(df)
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            st.session_state.product_df = df
            st.success(f"Loaded {len(df)} rows.")
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.product_df is not None:
        df = st.session_state.product_df.copy()

        # Validation
        val_errors = []
        for col in ["exw_cost","sell_price","unit_weight_kg","unit_volume_m3","units_per_shipment","distance_km"]:
            bad = df[~df[col].apply(validate_positive)].shape[0]
            if bad:
                val_errors.append(f"{col}: {bad} invalid")
        if val_errors:
            st.warning("Data validation → " + "; ".join(val_errors))

        # Core calcs
        results = compute_landed_costs(
            df, currency=st.session_state.config["currency"],
            cost_params=st.session_state.config["cost_params"]
        )
        results = co2_estimate(results, emission_factors=st.session_state.config["emission_factors"])
        results["margin_density_index"] = compute_margin_density_index(results)

        st.markdown('<div class="section-title">Target margin → break-even freight</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        target_margin_pct = st.slider("Target margin (%)", min_value=0.0, max_value=80.0, value=25.0, step=0.5)
        results["breakeven_freight_per_shipment"] = results.apply(
            lambda r: compute_break_even_freight(
                exw_cost=r["exw_cost"],
                sell_price=r["sell_price"],
                units_per_shipment=r["units_per_shipment"],
                insurance_rate_pct=st.session_state.config["cost_params"]["insurance_rate_pct"],
                customs_duty_pct=st.session_state.config["cost_params"]["customs_duty_pct"],
                other_fees_per_unit=st.session_state.config["cost_params"]["other_fees_per_unit"],
                target_margin_pct=target_margin_pct
            ),
            axis=1
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        show_cols = [
            "product_name","shipment_mode","distance_km",
            "exw_cost","sell_price","landed_cost_per_unit","unit_margin","unit_margin_pct",
            "units_per_shipment","freight_per_shipment","freight_per_unit",
            "co2e_per_unit","co2e_per_shipment","margin_density_index",
            "breakeven_freight_per_shipment"
        ]
        view = results.copy()
        money_cols = ["exw_cost","sell_price","landed_cost_per_unit","unit_margin","freight_per_unit"]
        pct_cols = ["unit_margin_pct"]
        for c in money_cols:
            view[c] = view[c].apply(lambda x: fmt_money(x, st.session_state.config["currency"]))
        for c in pct_cols:
            view[c] = view[c].apply(fmt_pct)
        st.dataframe(view[show_cols], use_container_width=True, hide_index=True, height=420)

        # Downloads (Step 6)
        b1, b2, b3 = st.columns([1,1,4])
        with b1:
            csv = results.to_csv(index=False).encode()
            st.download_button("⬇️ CSV", csv, file_name="results.csv", mime="text/csv")
        with b2:
            xlsx_buf = BytesIO()
            with pd.ExcelWriter(xlsx_buf, engine="xlsxwriter") as writer:
                results.to_excel(writer, index=False, sheet_name="Results")
            st.download_button("⬇️ Excel", xlsx_buf.getvalue(),
                               file_name="results.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with b3:
            st.caption("Exports preserve numeric precision; Excel sheet uses plain values for easy modeling.")
        st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# TAB 2: SINGLE-PRODUCT MODE
# ==============================================================================
with tabs[1]:
    st.caption("Enter one product’s parameters → units per container, utilization, per-unit freight, delivered margin, MDI, and CO₂.")

    # ---- Workbench (Step 5)
    st.markdown('<div class="section-title">Workbench</div>', unsafe_allow_html=True)
    wb = st.container()
    with wb:
        left, right = st.columns([0.38, 0.62])

        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Input")
            product_name = st.text_input("Product name", value="18\" Alloy Wheel (boxed)")

            c1, c2, c3 = st.columns(3)
            box_L_cm = c1.number_input("Box Length (cm)", value=52.0, step=0.5, format="%.1f")
            box_W_cm = c2.number_input("Box Width (cm)",  value=52.0, step=0.5, format="%.1f")
            box_H_cm = c3.number_input("Box Height (cm)", value=28.0, step=0.5, format="%.1f")

            unit_weight_kg = st.number_input("Weight per unit incl. packaging (kg)", value=12.0, step=0.1, format="%.1f")
            exw_cost = st.number_input(f"Manufacturing/EXW cost ({st.session_state.config['currency']}/unit)", value=80.0, step=0.1, format="%.2f")
            sell_price = st.number_input(f"Sales price ({st.session_state.config['currency']}/unit)", value=140.0, step=0.1, format="%.2f")

            st.markdown("**Shipment Costs**")
            inland_per_shipment = st.number_input("Inland handling per shipment", value=float(st.session_state.config["cost_params"]["port_handling_per_shipment"]), step=1.0, format="%.2f")
            insurance_pct = st.number_input("Insurance (% of cargo value)", value=float(st.session_state.config["cost_params"]["insurance_rate_pct"]), step=0.05, format="%.2f")
            duty_pct = st.number_input("Duty (% of declared/CIF value)", value=float(st.session_state.config["cost_params"]["customs_duty_pct"]), step=0.1, format="%.2f")
            other_fee_unit = st.number_input("Other fees per unit", value=float(st.session_state.config["cost_params"]["other_fees_per_unit"]), step=0.1, format="%.2f")

            st.markdown("**Commercial Terms & Transport**")
            incoterm = st.selectbox("Incoterm", ["EXW","CIF","DDP"], index=0,
                                    help="EXW: you pay all logistics; CIF: freight+insurance included to port; DDP: seller covers freight+insurance+duty+inland.")
            transport_mode = st.selectbox("Transport mode", ["sea","road","rail","air"], index=0)
            distance_km = st.number_input("Distance (km)", value=10800.0, step=50.0, format="%.0f")

            st.markdown("**FCL Freight (per container)**")
            fcl_20 = st.number_input("20ft rate", value=6500.0, step=50.0, format="%.2f")
            fcl_40 = st.number_input("40ft rate", value=10500.0, step=50.0, format="%.2f")
            fcl_40hc = st.number_input("40HC rate", value=11000.0, step=50.0, format="%.2f")

            st.markdown("**Container payload (editable)**")
            max_payload_20 = st.number_input("20ft max payload (kg)", value=28200.0, step=100.0, format="%.0f")
            max_payload_40 = st.number_input("40ft max payload (kg)", value=26500.0, step=100.0, format="%.0f")
            max_payload_40hc = st.number_input("40HC max payload (kg)", value=26500.0, step=100.0, format="%.0f")

            st.markdown("**LCL**")
            lcl_units = st.number_input("Units (LCL lot)", value=13, step=1)
            lcl_rate_per_cbm = st.number_input("LCL rate (per CBM)", value=85.0, step=1.0, format="%.2f")
            st.markdown('</div>', unsafe_allow_html=True)

        with right:
            # Derived values
            unit_volume_m3 = (box_L_cm/100.0)*(box_W_cm/100.0)*(box_H_cm/100.0)
            unit_dims_m = (box_L_cm/100.0, box_W_cm/100.0, box_H_cm/100.0)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Computed")
            st.write(f"• Unit volume: **{unit_volume_m3:.6f} m³** • Unit weight: **{unit_weight_kg:.2f} kg**")
            st.write(f"• Cost/Price: **{fmt_money(exw_cost, st.session_state.config['currency'])} → {fmt_money(sell_price, st.session_state.config['currency'])}**")
            st.markdown('</div>', unsafe_allow_html=True)

            # Container geometry
            containers = {
                "20ft": {"dims": (5.90, 2.35, 2.39), "payload": max_payload_20, "rate": fcl_20},
                "40ft": {"dims": (12.03, 2.35, 2.39), "payload": max_payload_40, "rate": fcl_40},
                "40HC": {"dims": (12.03, 2.35, 2.69), "payload": max_payload_40hc, "rate": fcl_40hc},
            }

            def best_pack(container_dims_m, payload_kg, unit_dims_m, unit_weight_kg):
                Lc, Wc, Hc = container_dims_m
                best = {"units": 0, "orientation": None, "vol_util": 0.0}
                cont_vol = Lc * Wc * Hc
                for orient in set(permutations(unit_dims_m, 3)):
                    L, W, H = orient
                    nL = int(np.floor(Lc / L)) if L>0 else 0
                    nW = int(np.floor(Wc / W)) if W>0 else 0
                    nH = int(np.floor(Hc / H)) if H>0 else 0
                    by_dims = max(0, nL) * max(0, nW) * max(0, nH)
                    by_weight = int(np.floor(payload_kg / unit_weight_kg)) if unit_weight_kg > 0 else 0
                    units = min(by_dims, by_weight)
                    vol_util = (units * (unit_dims_m[0]*unit_dims_m[1]*unit_dims_m[2])) / cont_vol if cont_vol > 0 else 0
                    if units > best["units"]:
                        best = {"units": units, "orientation": orient, "vol_util": vol_util}
                return best

            def delivered_unit_margin(units, freight_per_shipment):
                """Incoterms-aware delivered unit economics."""
                if units <= 0:
                    return 0.0, 0.0, 0.0

                include_freight   = (incoterm == "EXW")
                include_insurance = (incoterm == "EXW")
                include_duty      = (incoterm in ["EXW","CIF"])
                include_inland    = (incoterm in ["EXW","CIF"])

                freight_unit   = (freight_per_shipment / units) if include_freight else 0.0
                insurance_unit = ((insurance_pct / 100.0) * exw_cost) if include_insurance else 0.0

                cif_base  = exw_cost + freight_unit + insurance_unit
                duty_unit = ((duty_pct / 100.0) * cif_base) if include_duty else 0.0
                inland_unit = (inland_per_shipment / units) if include_inland else 0.0

                landed = exw_cost + freight_unit + insurance_unit + duty_unit + other_fee_unit + inland_unit
                unit_margin = sell_price - landed
                mdi = unit_margin / unit_volume_m3 if unit_volume_m3 > 0 else 0.0
                return landed, unit_margin, mdi

            # CO₂ factor map
            ef_local = st.session_state.config["emission_factors"]
            per_ton_km_factor = {
                "sea":  ef_local["sea_kgco2_per_ton_km"],
                "road": ef_local["road_kgco2_per_ton_km"],
                "rail": ef_local["rail_kgco2_per_ton_km"],
                "air":  ef_local["air_kgco2_per_ton_km"],
            }[transport_mode]

            # LCL block
            lcl_cbm = lcl_units * unit_volume_m3
            lcl_freight = lcl_cbm * lcl_rate_per_cbm
            landed_lcl, margin_lcl, mdi_lcl = delivered_unit_margin(lcl_units, lcl_freight)

            shipment_weight_ton = (lcl_units * unit_weight_kg) / 1000.0
            co2_freight_lcl = shipment_weight_ton * distance_km * per_ton_km_factor
            co2_handling = ef_local.get("port_handling_kgco2_per_shipment", 0.0)
            co2_shipment_lcl = co2_freight_lcl + co2_handling
            co2_unit_lcl = co2_shipment_lcl / max(lcl_units, 1)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("LCL Lot Size")
            st.write(
                f'Per-unit freight **{fmt_money(lcl_freight/max(lcl_units,1), st.session_state.config["currency"])}** · '
                f'Delivered margin **{fmt_money(margin_lcl, st.session_state.config["currency"])}** · '
                f'MDI **{mdi_lcl:,.0f} {st.session_state.config["currency"]}/m³** · '
                f'CO₂ **{co2_unit_lcl:,.2f} kg/unit** · **{co2_shipment_lcl:,.0f} kg/shipment**'
            )
            st.markdown('</div>', unsafe_allow_html=True)

            # FCL blocks
            st.markdown('<div class="section-title">Shipment Economics — FCL</div>', unsafe_allow_html=True)
            for name, meta in containers.items():
                dims = meta["dims"]
                pack = best_pack(dims, meta["payload"], unit_dims_m, unit_weight_kg)
                units = pack["units"]
                vol_util_pct = 100.0 * pack["vol_util"]
                landed, unit_margin, mdi = delivered_unit_margin(units, meta["rate"])
                per_unit_freight = meta["rate"] / max(units, 1)

                shipment_weight_ton = (units * unit_weight_kg) / 1000.0
                co2_freight = shipment_weight_ton * distance_km * per_ton_km_factor
                co2_handling = ef_local.get("port_handling_kgco2_per_shipment", 0.0)
                co2_shipment = co2_freight + co2_handling
                co2_unit = co2_shipment / max(units, 1)

                cont_cube_m3 = dims[0] * dims[1] * dims[2]
                limiter_res = compute_fcl_limiter(
                    payload_kg=meta["payload"],
                    cube_m3=cont_cube_m3,
                    unit_weight_kg=unit_weight_kg,
                    unit_volume_m3=unit_volume_m3
                )

                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown(f"### {name}")

                # utilization bar
                st.markdown(
                    f'<div style="height:10px;background:#2b2f3a;border-radius:999px;overflow:hidden;">'
                    f'<div style="height:100%;width:{min(100,max(0,vol_util_pct))}%;background:{ACCENT};"></div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Units per shipment", f"{units}")
                c2.metric("Volume util.", f"{vol_util_pct:.1f}%")
                c3.metric(f"Per-unit freight ({st.session_state.config['currency']})", f"{per_unit_freight:,.2f}")
                c4.metric("Margin density", f"{mdi:,.0f}")

                lc1, lc2, lc3 = st.columns(3)
                if limiter_res["limiter"] == "weight":
                    limiter_label = f"Weight-limited @ {limiter_res['binding_units']} units"
                    abs_label = f"{limiter_res['other_headroom_abs']:.2f} m³ free"
                elif limiter_res["limiter"] == "volume":
                    limiter_label = f"Volume-limited @ {limiter_res['binding_units']} units"
                    abs_label = f"{limiter_res['other_headroom_abs']:.0f} kg free"
                elif limiter_res["limiter"] == "none":
                    limiter_label = "Not feasible (too large/heavy)"
                    abs_label = "n/a"
                else:
                    limiter_label = "Limiter: unknown"
                    abs_label = "n/a"

                lc1.metric("Limiter", limiter_label)
                lc2.metric("Headroom (other, %)", f"{limiter_res['other_headroom_pct']*100:,.1f}%")
                lc3.metric("Headroom (other, abs)", abs_label)

                if limiter_res["note"]:
                    st.caption(limiter_res["note"])
                else:
                    st.caption("Limiter is threshold-based (payload vs cube). Geometric packing may reduce effective units.")

                Lc, Wc, Hc = dims
                if pack["orientation"]:
                    L, W, H = pack["orientation"]
                    st.caption(f"Best orientation: {L:.2f}×{H:.2f}×{W:.2f} | Container: {Lc:.2f}×{Wc:.2f}×{Hc:.2f}")

                st.markdown(
                    f'<div style="color:{MUTED};font-size:0.95rem;">'
                    f'Delivered margin (unit): <b>{fmt_money(unit_margin, st.session_state.config["currency"])}</b> · '
                    f'Delivered margin (shipment): <b>{fmt_money(unit_margin*units, st.session_state.config["currency"])}</b> · '
                    f'CO₂: <b>{co2_unit:,.2f} kg/unit</b> · <b>{co2_shipment:,.0f} kg/shipment</b>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# TAB 3: QUICK ORDER (single quote → margin after freight) — with Shipment Type
# ==============================================================================
with tabs[2]:
    st.caption("Fast calculator: enter a customer order and the freight quote to get margin after freight.")

    left, right = st.columns([0.45, 0.55])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Order Inputs")

        q_product = st.text_input("Product name", value='Magnesium Wheel (18")')
        q_qty = st.number_input("Order quantity (units)", min_value=1, value=2500, step=50)

        # Commercials
        q_sell = st.number_input(f"Unit price — sell ({st.session_state.config['currency']})", min_value=0.0, value=145.0, step=1.0, format="%.2f")
        q_exw  = st.number_input(f"Cost of goods — EXW ({st.session_state.config['currency']})", min_value=0.0, value=72.0, step=1.0, format="%.2f")

        # Shipment type
        ship_type = st.selectbox("Shipment type", ["LCL", "20ft", "40ft", "40HC"], index=2)

        # --- LCL inputs (per CBM) ---
        if ship_type == "LCL":
            unit_volume_m3 = st.number_input("Unit volume (m³)", min_value=0.0001, value=0.0400, step=0.001, format="%.4f",
                                             help="Volume per unit including packaging.")
            lcl_rate_per_cbm = st.number_input(f"LCL rate (per CBM, {st.session_state.config['currency']})",
                                               min_value=0.0, value=85.0, step=1.0, format="%.2f")
            # For LCL we ignore 'quote type' and use per-CBM rate
            q_quote_type = "Per unit (derived)"
            q_freight_quote = 0.0
            q_units_per_ctr = None
        else:
            # --- FCL inputs (per container / shipment / unit) ---
            q_quote_type = st.selectbox("Freight quote type", ["Total shipment", "Per container", "Per unit"], index=1,
                                        help="If 'Per container', set Units per container below.")
            q_freight_quote = st.number_input(f"Freight quote amount ({st.session_state.config['currency']})",
                                              min_value=0.0, value=10500.0, step=50.0, format="%.2f")
            # You can estimate this from packing models later; for now user can enter it.
            default_upc = 1000 if ship_type in {"40ft","40HC"} else 600
            q_units_per_ctr = st.number_input("Units per container (FCL only)",
                                              min_value=1, value=default_upc, step=10)

        # Terms & adders (reuse sidebar config)
        incoterm_q = st.selectbox("Incoterm", ["EXW", "CIF", "DDP"], index=0,
                                  help="EXW: you pay all logistics; CIF: freight+insurance to port included by seller; DDP: seller covers freight/insurance/duty/inland.")
        cp = st.session_state.config["cost_params"]
        q_ins_pct   = st.number_input("Insurance rate (% of cargo value)", value=float(cp["insurance_rate_pct"]), step=0.05, format="%.2f")
        q_duty_pct  = st.number_input("Customs duty (% of CIF value)", value=float(cp["customs_duty_pct"]), step=0.1, format="%.2f")
        q_inland    = st.number_input(f"Inland/port handling per shipment ({st.session_state.config['currency']})", value=float(cp["port_handling_per_shipment"]), step=10.0, format="%.2f")
        q_other_u   = st.number_input(f"Other fees per unit ({st.session_state.config['currency']})", value=float(cp["other_fees_per_unit"]), step=0.1, format="%.2f")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        import math

        # ---------- Freight allocation ----------
        if ship_type == "LCL":
            # per-unit freight = unit volume × LCL rate
            freight_per_unit = unit_volume_m3 * lcl_rate_per_cbm
            containers_used = None
        else:
            # FCL allocation
            if q_quote_type == "Total shipment":
                freight_per_unit = q_freight_quote / q_qty if q_qty > 0 else 0.0
                containers_used = None
            elif q_quote_type == "Per container":
                n_ctr = math.ceil(q_qty / max(1, q_units_per_ctr))
                freight_per_unit = (q_freight_quote * n_ctr) / q_qty
                containers_used = n_ctr
            else:  # Per unit quote
                freight_per_unit = q_freight_quote
                containers_used = None

        # ---------- Incoterm switches ----------
        include_freight   = (incoterm_q == "EXW")
        include_insurance = (incoterm_q == "EXW")
        include_duty      = (incoterm_q in ["EXW", "CIF"])
        include_inland    = (incoterm_q in ["EXW", "CIF"])

        # Insurance is % of cargo value (EXW). Duty is % of CIF (EXW + freight + insurance).
        insurance_unit = ((q_ins_pct / 100.0) * q_exw) if include_insurance else 0.0
        cif_base       = q_exw + (freight_per_unit if include_freight else 0.0) + insurance_unit
        duty_unit      = ((q_duty_pct / 100.0) * cif_base) if include_duty else 0.0
        inland_unit    = (q_inland / q_qty) if (include_inland and q_qty > 0) else 0.0

        landed_unit = q_exw + (freight_per_unit if include_freight else 0.0) + insurance_unit + duty_unit + q_other_u + inland_unit
        margin_unit = q_sell - landed_unit
        margin_pct  = (margin_unit / q_sell)*100 if q_sell > 0 else 0.0
        total_margin = margin_unit * q_qty

        # Sensitivity: ±10% freight (only affects EXW cases where freight is included)
        def recompute_total(fpu):
            lu = q_exw + (fpu if include_freight else 0.0) + insurance_unit + duty_unit + q_other_u + inland_unit
            return (q_sell - lu) * q_qty
        tm_minus = recompute_total(freight_per_unit * 0.9)
        tm_plus  = recompute_total(freight_per_unit * 1.1)

        # ---------- Present ----------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Result — Margin after Freight")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Margin / unit", fmt_money(margin_unit, st.session_state.config["currency"]))
        c2.metric("Margin %", f"{margin_pct:.1f}%")
        c3.metric("Total margin", fmt_money(total_margin, st.session_state.config["currency"]))
        c4.metric("Allocated freight / unit", fmt_money(freight_per_unit if include_freight else 0.0, st.session_state.config["currency"]))

        detail = (
            f"**Landed cost / unit:** {fmt_money(landed_unit, st.session_state.config['currency'])}  · "
            f"Components: EXW {fmt_money(q_exw, st.session_state.config['currency'])}"
            f"{' + Freight ' + fmt_money(freight_per_unit, st.session_state.config['currency']) if include_freight else ''}"
            f"{' + Insurance ' + fmt_money(insurance_unit, st.session_state.config['currency']) if include_insurance else ''}"
            f"{' + Duty ' + fmt_money(duty_unit, st.session_state.config['currency']) if include_duty else ''}"
            f"{' + Inland ' + fmt_money(inland_unit, st.session_state.config['currency']) if include_inland else ''}"
            f" + Other {fmt_money(q_other_u, st.session_state.config['currency'])}"
        )
        if containers_used:
            detail += f"  · Containers: **{containers_used} × {ship_type}**"
        st.write(detail)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Freight Sensitivity (±10%)")
        s1, s2 = st.columns(2)
        with s1:
            metric_card("Lower freight (−10%) — Total margin", fmt_money(tm_minus, st.session_state.config["currency"]))
        with s2:
            metric_card("Higher freight (+10%) — Total margin", fmt_money(tm_plus, st.session_state.config["currency"]))
        st.markdown('</div>', unsafe_allow_html=True)
