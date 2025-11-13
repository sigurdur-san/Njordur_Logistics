# app.py — Njörður Logistics Simulator (UI polished + robust logo)

import os
import base64
from datetime import datetime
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
    page_title="Njörður Logistics Simulator",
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

/* Save button styling - Njörður font, small, sleek, not bold (same as header) */
.stButton>button {{
  font-family: 'Njordur', ui-sans-serif, system-ui, sans-serif;
}}

/* Target Save buttons by class added by JavaScript - use exact font name from @font-face */
.njordur-save-button {{
  font-family: 'Njordur', ui-sans-serif, system-ui, sans-serif !important;
  font-size: 0.85rem !important;
  font-weight: normal !important;
  letter-spacing: 0.05rem !important;
}}



/* Saved state buttons styling - smaller font for all sidebar buttons */
[data-testid="stSidebar"] .stButton>button {{
  font-size: 0.8rem !important;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  padding: 0.4rem 0.6rem !important;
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
        DATA_DIR / "Undirskrift-Logo.png",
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
if "saved_states" not in st.session_state:
    st.session_state.saved_states = []

# Helper function to save current state
def save_current_state(tab_name: str, state_data: dict, state_name: str = None):
    """Save the current state to the saved states list."""
    if state_name is None:
        state_name = f"{tab_name} - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    
    # Handle DataFrame serialization
    serialized_data = {}
    for key, value in state_data.items():
        if isinstance(value, pd.DataFrame):
            # Convert DataFrame to dict for serialization
            serialized_data[key] = value.to_dict('records')
            serialized_data[f"{key}_is_df"] = True
        else:
            serialized_data[key] = value
    
    saved_state = {
        "name": state_name,
        "tab": tab_name,
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M'),
        "data": serialized_data
    }
    st.session_state.saved_states.append(saved_state)
    st.toast(f"Saved: {state_name}", icon="✅")

# -----------------------------------------------------------------------------
# SIDEBAR - Logo and Saved States
# -----------------------------------------------------------------------------
with st.sidebar:
    if logo_bytes:
        st.image(logo_bytes, use_container_width=True)
    
    st.markdown('<div class="section-title">Saved Pages</div>', unsafe_allow_html=True)
    
    if st.session_state.saved_states:
        for idx, saved_state in enumerate(st.session_state.saved_states):
            state_name = saved_state.get("name", f"Saved State {idx + 1}")
            state_tab = saved_state.get("tab", "Unknown")
            state_time = saved_state.get("timestamp", "")
            
            col1, col2 = st.columns([4, 1])
            with col1:
                # Truncate long names to fit on one line
                display_name = state_name if len(state_name) <= 28 else state_name[:25] + "..."
                if st.button(f"📄 {display_name}", key=f"load_{idx}", use_container_width=True):
                    # Restore the saved state
                    if "data" in saved_state:
                        restore_data = saved_state["data"]
                        # Handle DataFrame restoration
                        for key, value in restore_data.items():
                            if key.endswith("_is_df") and restore_data.get(key):
                                df_key = key.replace("_is_df", "")
                                if df_key in restore_data:
                                    st.session_state[df_key] = pd.DataFrame(restore_data[df_key])
                            elif not key.endswith("_is_df") and key != "tab":
                                st.session_state[key] = value
                        # Store which tab to switch to
                        st.session_state["active_tab"] = state_tab
                        st.session_state["restored_state_name"] = state_name
                    st.rerun()
            with col2:
                # Delete button with smaller styling
                if st.button("🗑️", key=f"delete_{idx}", use_container_width=True):
                    st.session_state.saved_states.pop(idx)
                    st.rerun()
            
            st.caption(f"{state_tab} • {state_time}")
            if idx < len(st.session_state.saved_states) - 1:
                st.markdown('<hr style="margin: 0.5rem 0; border: none; border-top: 1px solid var(--border);">', unsafe_allow_html=True)
    
    # Add JavaScript to style delete buttons and save buttons after render (only once)
    if st.session_state.saved_states:
        st.markdown("""
            <script>
            setTimeout(function() {
                const buttons = document.querySelectorAll('[data-testid="stSidebar"] button');
                buttons.forEach(btn => {
                    if (btn.textContent.includes('🗑️')) {
                        btn.style.fontSize = '0.65rem';
                        btn.style.padding = '0.3rem 0.5rem';
                        btn.style.minWidth = '2.5rem';
                        btn.style.display = 'flex';
                        btn.style.alignItems = 'center';
                        btn.style.justifyContent = 'center';
                        btn.style.lineHeight = '1';
                    }
                });
            }, 100);
            </script>
        """, unsafe_allow_html=True)
    
    # Style save buttons with Njörður font (same as header) - using JavaScript for reliability
    st.markdown("""
        <script>
        function styleSaveButtons() {
            const allButtons = document.querySelectorAll('button');
            allButtons.forEach(btn => {
                const btnText = btn.textContent.trim();
                if (btnText === 'Save') {
                    // Use the exact font name from @font-face: 'Njordur'
                    // Apply with setProperty and !important to override Streamlit defaults
                    btn.style.setProperty('font-family', "'Njordur', ui-sans-serif, system-ui, sans-serif", 'important');
                    btn.style.setProperty('font-size', '0.85rem', 'important');
                    btn.style.setProperty('font-weight', 'normal', 'important');
                    btn.style.setProperty('letter-spacing', '0.05rem', 'important');
                    btn.style.setProperty('padding', '0.4rem 0.8rem', 'important');
                    // Add a class for additional CSS targeting
                    btn.classList.add('njordur-save-button');
                    // Force reflow to ensure font loads
                    btn.offsetHeight;
                }
            });
        }
        // Run multiple times to catch dynamically rendered buttons
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', styleSaveButtons);
        } else {
            styleSaveButtons();
        }
        setTimeout(styleSaveButtons, 100);
        setTimeout(styleSaveButtons, 300);
        setTimeout(styleSaveButtons, 500);
        // Also use MutationObserver to catch buttons added later
        const observer = new MutationObserver(styleSaveButtons);
        observer.observe(document.body, { childList: true, subtree: true });
        </script>
    """, unsafe_allow_html=True)
    
    if not st.session_state.saved_states:
        st.caption("No saved pages yet. Use the Save button in any tab to save your current state.")

# -----------------------------------------------------------------------------
# HEADER: title only (logo is in sidebar)
# -----------------------------------------------------------------------------
st.markdown("<h1 style='text-align: center; margin-top: -0.4rem; font-family: \"Njordur\", ui-sans-serif, system-ui, sans-serif; font-size: 2rem; font-weight: normal;'>Njörður Logistics Simulator</h1>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# WORKBENCH + RESULTS (Steps 5,6,9)
# -----------------------------------------------------------------------------
tabs = st.tabs(["📚 Library Mode", "📦 Single-Product Mode", "🧮 Quick Order"])

# Show message if a state was just restored
if "restored_state_name" in st.session_state:
    st.success(f"✅ Restored: {st.session_state.restored_state_name}")
    # Clear the message after showing
    del st.session_state["restored_state_name"]

# ==============================================================================
# TAB 1: LIBRARY MODE
# ==============================================================================
with tabs[0]:
    # Save button
    save_col1, save_col2 = st.columns([3, 1])
    with save_col1:
        save_name_lib = st.text_input("Save as", placeholder="Enter name for this saved state", key="save_name_lib", label_visibility="collapsed")
    with save_col2:
        if st.button("Save", key="save_lib", use_container_width=True):
            state_data = {
                "product_df": st.session_state.product_df,
                "config": st.session_state.config.copy()
            }
            save_current_state("Library Mode", state_data, save_name_lib if save_name_lib else None)
    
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
    
    # Show restored state message if applicable
    if "product_df" in st.session_state and st.session_state.product_df is not None:
        if isinstance(st.session_state.product_df, pd.DataFrame) and len(st.session_state.product_df) > 0:
            if not uploaded:  # Only show if not just uploaded
                st.info(f"📄 Using saved data: {len(st.session_state.product_df)} products loaded.")
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.product_df is not None:
        # Ensure it's a DataFrame
        if not isinstance(st.session_state.product_df, pd.DataFrame):
            if isinstance(st.session_state.product_df, list):
                st.session_state.product_df = pd.DataFrame(st.session_state.product_df)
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
    # Save button
    save_col1, save_col2 = st.columns([3, 1])
    with save_col1:
        save_name_sp = st.text_input("Save as", placeholder="Enter name for this saved state", key="save_name_sp", label_visibility="collapsed")
    with save_col2:
        save_button_sp = st.button("Save", key="save_sp", use_container_width=True)
    
    st.markdown("### Product Analysis Calculator")
    st.caption("Analyze a single product's shipping economics, container utilization, margins, and CO₂ emissions across different shipment options.")

    # ---- Product Information
    st.markdown('<div class="section-title">Product Information</div>', unsafe_allow_html=True)
    wb = st.container()
    with wb:
        left, right = st.columns([0.42, 0.58])

        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Product Details**")
            # Get restored values or use defaults
            default_product_name = st.session_state.get("product_name", "18\" Alloy Wheel (boxed)")
            default_box_L = st.session_state.get("box_L_cm", 52.0)
            default_box_W = st.session_state.get("box_W_cm", 52.0)
            default_box_H = st.session_state.get("box_H_cm", 28.0)
            default_weight = st.session_state.get("unit_weight_kg", 12.0)
            default_exw = st.session_state.get("exw_cost", 80.0)
            default_sell = st.session_state.get("sell_price", 140.0)
            default_inland = st.session_state.get("inland_per_shipment", float(st.session_state.config["cost_params"]["port_handling_per_shipment"]))
            default_insurance = st.session_state.get("insurance_pct", float(st.session_state.config["cost_params"]["insurance_rate_pct"]))
            default_duty = st.session_state.get("duty_pct", float(st.session_state.config["cost_params"]["customs_duty_pct"]))
            default_other = st.session_state.get("other_fee_unit", float(st.session_state.config["cost_params"]["other_fees_per_unit"]))
            default_incoterm_idx = ["EXW","CIF","DDP"].index(st.session_state.get("incoterm", "EXW")) if st.session_state.get("incoterm", "EXW") in ["EXW","CIF","DDP"] else 0
            default_mode_idx = ["sea","road","rail","air"].index(st.session_state.get("transport_mode", "sea")) if st.session_state.get("transport_mode", "sea") in ["sea","road","rail","air"] else 0
            default_distance = st.session_state.get("distance_km", 10800.0)
            default_fcl_20 = st.session_state.get("fcl_20", 6500.0)
            default_fcl_40 = st.session_state.get("fcl_40", 10500.0)
            default_fcl_40hc = st.session_state.get("fcl_40hc", 11000.0)
            default_payload_20 = st.session_state.get("max_payload_20", 28200.0)
            default_payload_40 = st.session_state.get("max_payload_40", 26500.0)
            default_payload_40hc = st.session_state.get("max_payload_40hc", 26500.0)
            default_lcl_units = st.session_state.get("lcl_units", 13)
            default_lcl_rate = st.session_state.get("lcl_rate_per_cbm", 85.0)
            
            product_name = st.text_input("Product Name", value=default_product_name, label_visibility="collapsed", placeholder="Enter product name")

            st.markdown('<div style="margin: 0.8rem 0 0.5rem 0; font-size: 0.85rem; color: var(--muted);">Package Dimensions</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            box_L_cm = c1.number_input("Length (cm)", value=default_box_L, step=0.5, format="%.1f", key="box_l")
            box_W_cm = c2.number_input("Width (cm)",  value=default_box_W, step=0.5, format="%.1f", key="box_w")
            box_H_cm = c3.number_input("Height (cm)", value=default_box_H, step=0.5, format="%.1f", key="box_h")

            st.markdown('<div style="margin: 1rem 0 0.5rem 0; font-size: 0.85rem; color: var(--muted);">Weight & Pricing</div>', unsafe_allow_html=True)
            unit_weight_kg = st.number_input("Unit Weight (kg)", value=default_weight, step=0.1, format="%.1f", help="Including packaging")
            exw_cost = st.number_input(f"EXW Cost ({st.session_state.config['currency']}/unit)", value=default_exw, step=0.1, format="%.2f", help="Manufacturing cost at origin")
            sell_price = st.number_input(f"Selling Price ({st.session_state.config['currency']}/unit)", value=default_sell, step=0.1, format="%.2f")

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<div style="margin: 0.5rem 0; font-size: 0.85rem; color: var(--muted);">Additional Costs</div>', unsafe_allow_html=True)
            inland_per_shipment = st.number_input("Inland Handling", value=default_inland, step=1.0, format="%.2f", help="Per shipment")
            insurance_pct = st.number_input("Insurance Rate (%)", value=default_insurance, step=0.05, format="%.2f", help="Percentage of cargo value")
            duty_pct = st.number_input("Customs Duty (%)", value=default_duty, step=0.1, format="%.2f", help="Percentage of CIF value")
            other_fee_unit = st.number_input("Other Fees per Unit", value=default_other, step=0.1, format="%.2f")

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<div style="margin: 0.5rem 0; font-size: 0.85rem; color: var(--muted);">Shipping Terms</div>', unsafe_allow_html=True)
            incoterm = st.selectbox("Incoterm", ["EXW","CIF","DDP"], index=default_incoterm_idx,
                                    help="EXW: buyer pays all logistics; CIF: freight+insurance to port included; DDP: seller covers all costs")
            transport_mode = st.selectbox("Transport Mode", ["sea","road","rail","air"], index=default_mode_idx)
            distance_km = st.number_input("Distance (km)", value=default_distance, step=50.0, format="%.0f")

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<div style="margin: 0.5rem 0; font-size: 0.85rem; color: var(--muted);">FCL Container Rates</div>', unsafe_allow_html=True)
            fcl_20 = st.number_input("20ft Container Rate", value=default_fcl_20, step=50.0, format="%.2f")
            fcl_40 = st.number_input("40ft Container Rate", value=default_fcl_40, step=50.0, format="%.2f")
            fcl_40hc = st.number_input("40HC Container Rate", value=default_fcl_40hc, step=50.0, format="%.2f")

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<div style="margin: 0.5rem 0; font-size: 0.85rem; color: var(--muted);">Container Payload Limits</div>', unsafe_allow_html=True)
            max_payload_20 = st.number_input("20ft Max Payload (kg)", value=default_payload_20, step=100.0, format="%.0f")
            max_payload_40 = st.number_input("40ft Max Payload (kg)", value=default_payload_40, step=100.0, format="%.0f")
            max_payload_40hc = st.number_input("40HC Max Payload (kg)", value=default_payload_40hc, step=100.0, format="%.0f")

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<div style="margin: 0.5rem 0; font-size: 0.85rem; color: var(--muted);">LCL Options</div>', unsafe_allow_html=True)
            lcl_units = st.number_input("LCL Lot Size (units)", value=default_lcl_units, step=1)
            lcl_rate_per_cbm = st.number_input("LCL Rate (per CBM)", value=default_lcl_rate, step=1.0, format="%.2f")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Handle save button click
            if save_button_sp:
                state_data = {
                    "product_name": product_name,
                    "box_L_cm": box_L_cm,
                    "box_W_cm": box_W_cm,
                    "box_H_cm": box_H_cm,
                    "unit_weight_kg": unit_weight_kg,
                    "exw_cost": exw_cost,
                    "sell_price": sell_price,
                    "inland_per_shipment": inland_per_shipment,
                    "insurance_pct": insurance_pct,
                    "duty_pct": duty_pct,
                    "other_fee_unit": other_fee_unit,
                    "incoterm": incoterm,
                    "transport_mode": transport_mode,
                    "distance_km": distance_km,
                    "fcl_20": fcl_20,
                    "fcl_40": fcl_40,
                    "fcl_40hc": fcl_40hc,
                    "max_payload_20": max_payload_20,
                    "max_payload_40": max_payload_40,
                    "max_payload_40hc": max_payload_40hc,
                    "lcl_units": lcl_units,
                    "lcl_rate_per_cbm": lcl_rate_per_cbm,
                    "config": st.session_state.config.copy(),
                    "tab": "Single-Product Mode"
                }
                save_current_state("Single-Product Mode", state_data, save_name_sp if save_name_sp else None)

        with right:
            # Derived values
            unit_volume_m3 = (box_L_cm/100.0)*(box_W_cm/100.0)*(box_H_cm/100.0)
            unit_dims_m = (box_L_cm/100.0, box_W_cm/100.0, box_H_cm/100.0)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Product Summary**")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Unit Volume", f"{unit_volume_m3:.4f} m³")
                st.metric("Unit Weight", f"{unit_weight_kg:.2f} kg")
            with col2:
                st.metric("EXW Cost", fmt_money(exw_cost, st.session_state.config['currency']))
                st.metric("Selling Price", fmt_money(sell_price, st.session_state.config['currency']))
            margin_before_freight = sell_price - exw_cost
            st.markdown(f'<div style="margin-top: 0.5rem; padding-top: 0.5rem; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.9rem;">Gross Margin: <b style="color: var(--ok);">{fmt_money(margin_before_freight, st.session_state.config["currency"])}</b> ({((margin_before_freight/sell_price)*100):.1f}%)</div>', unsafe_allow_html=True)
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
            st.markdown("**LCL Shipment Analysis**")
            lcl_col1, lcl_col2, lcl_col3 = st.columns(3)
            with lcl_col1:
                st.metric("Freight per Unit", fmt_money(lcl_freight/max(lcl_units,1), st.session_state.config["currency"]))
                st.metric("Total Freight", fmt_money(lcl_freight, st.session_state.config["currency"]))
            with lcl_col2:
                st.metric("Unit Margin", fmt_money(margin_lcl, st.session_state.config["currency"]))
                st.metric("Margin Density", f"{mdi_lcl:,.0f} {st.session_state.config['currency']}/m³")
            with lcl_col3:
                st.metric("CO₂ per Unit", f"{co2_unit_lcl:,.2f} kg")
                st.metric("Total CO₂", f"{co2_shipment_lcl:,.0f} kg")
            st.markdown('</div>', unsafe_allow_html=True)

            # FCL blocks
            st.markdown('<div class="section-title">Full Container Load (FCL) Analysis</div>', unsafe_allow_html=True)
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
                st.markdown(f"### {name} Container")

                # utilization bar
                st.markdown(
                    f'<div style="margin: 0.5rem 0 1rem 0;"><div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.3rem;"><span style="font-size: 0.85rem; color: var(--muted);">Volume Utilization</span><span style="font-size: 0.85rem; color: var(--muted);">{vol_util_pct:.1f}%</span></div>'
                    f'<div style="height:12px;background:#2b2f3a;border-radius:999px;overflow:hidden;">'
                    f'<div style="height:100%;width:{min(100,max(0,vol_util_pct))}%;background:{ACCENT};transition: width 0.3s;"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

                # Main metrics
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Units per Container", f"{units:,}")
                c2.metric("Volume Utilization", f"{vol_util_pct:.1f}%")
                c3.metric("Freight per Unit", fmt_money(per_unit_freight, st.session_state.config['currency']))
                c4.metric("Margin Density Index", f"{mdi:,.0f} {st.session_state.config['currency']}/m³")

                st.markdown('<hr class="divider">', unsafe_allow_html=True)

                # Limiter and headroom
                lc1, lc2, lc3 = st.columns(3)
                if limiter_res["limiter"] == "weight":
                    limiter_label = f"Weight-limited ({limiter_res['binding_units']} units)"
                    abs_label = f"{limiter_res['other_headroom_abs']:.2f} m³ available"
                    limiter_color = WARN
                elif limiter_res["limiter"] == "volume":
                    limiter_label = f"Volume-limited ({limiter_res['binding_units']} units)"
                    abs_label = f"{limiter_res['other_headroom_abs']:.0f} kg available"
                    limiter_color = WARN
                elif limiter_res["limiter"] == "none":
                    limiter_label = "Not feasible"
                    abs_label = "Product too large/heavy"
                    limiter_color = ERR
                else:
                    limiter_label = "Unknown"
                    abs_label = "n/a"
                    limiter_color = MUTED

                lc1.markdown(f'<div style="font-size: 0.85rem; color: var(--muted);">Capacity Limiter</div><div style="color: {limiter_color}; font-weight: 600;">{limiter_label}</div>', unsafe_allow_html=True)
                lc2.metric("Available Headroom (%)", f"{limiter_res['other_headroom_pct']*100:,.1f}%")
                lc3.markdown(f'<div style="font-size: 0.85rem; color: var(--muted);">Available Headroom</div><div style="color: var(--muted);">{abs_label}</div>', unsafe_allow_html=True)

                # Orientation info
                Lc, Wc, Hc = dims
                if pack["orientation"]:
                    L, W, H = pack["orientation"]
                    st.caption(f"📦 Optimal packing: {L:.2f}m × {H:.2f}m × {W:.2f}m | Container: {Lc:.2f}m × {Wc:.2f}m × {Hc:.2f}m")

                st.markdown('<hr class="divider">', unsafe_allow_html=True)

                # Financial and environmental summary
                st.markdown("**Economics & Environmental Impact**")
                econ_col1, econ_col2, econ_col3, econ_col4 = st.columns(4)
                with econ_col1:
                    st.metric("Unit Margin", fmt_money(unit_margin, st.session_state.config["currency"]))
                with econ_col2:
                    st.metric("Total Shipment Margin", fmt_money(unit_margin*units, st.session_state.config["currency"]))
                with econ_col3:
                    st.metric("CO₂ per Unit", f"{co2_unit:,.2f} kg")
                with econ_col4:
                    st.metric("Total CO₂", f"{co2_shipment:,.0f} kg")
                
                st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# TAB 3: QUICK ORDER (single quote → margin after freight) — with Shipment Type
# ==============================================================================
with tabs[2]:
    # Save button
    save_col1, save_col2 = st.columns([3, 1])
    with save_col1:
        save_name_qo = st.text_input("Save as", placeholder="Enter name for this saved state", key="save_name_qo", label_visibility="collapsed")
    with save_col2:
        save_button_qo = st.button("Save", key="save_qo", use_container_width=True)
    
    st.caption("Fast calculator: enter a customer order and the freight quote to get margin after freight.")

    left, right = st.columns([0.45, 0.55])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Order Inputs")

        # Get restored values or use defaults
        default_q_product = st.session_state.get("q_product", 'Magnesium Wheel (18")')
        default_q_qty = st.session_state.get("q_qty", 2500)
        default_q_sell = st.session_state.get("q_sell", 145.0)
        default_q_exw = st.session_state.get("q_exw", 72.0)
        default_ship_type_idx = ["LCL", "20ft", "40ft", "40HC"].index(st.session_state.get("ship_type", "40ft")) if st.session_state.get("ship_type", "40ft") in ["LCL", "20ft", "40ft", "40HC"] else 2
        default_q_quote_type_idx = ["Total shipment", "Per container", "Per unit"].index(st.session_state.get("q_quote_type", "Per container")) if st.session_state.get("q_quote_type", "Per container") in ["Total shipment", "Per container", "Per unit"] else 1
        default_q_freight_quote = st.session_state.get("q_freight_quote", 10500.0)
        default_q_units_per_ctr = st.session_state.get("q_units_per_ctr", 1000)
        default_unit_volume_m3 = st.session_state.get("unit_volume_m3", 0.0400)
        default_lcl_rate_per_cbm = st.session_state.get("lcl_rate_per_cbm", 85.0)
        default_incoterm_q_idx = ["EXW", "CIF", "DDP"].index(st.session_state.get("incoterm_q", "EXW")) if st.session_state.get("incoterm_q", "EXW") in ["EXW", "CIF", "DDP"] else 0
        default_q_ins_pct = st.session_state.get("q_ins_pct", float(st.session_state.config["cost_params"]["insurance_rate_pct"]))
        default_q_duty_pct = st.session_state.get("q_duty_pct", float(st.session_state.config["cost_params"]["customs_duty_pct"]))
        default_q_inland = st.session_state.get("q_inland", float(st.session_state.config["cost_params"]["port_handling_per_shipment"]))
        default_q_other_u = st.session_state.get("q_other_u", float(st.session_state.config["cost_params"]["other_fees_per_unit"]))

        q_product = st.text_input("Product name", value=default_q_product)
        q_qty = st.number_input("Order quantity (units)", min_value=1, value=default_q_qty, step=50)

        # Commercials
        q_sell = st.number_input(f"Unit price — sell ({st.session_state.config['currency']})", min_value=0.0, value=default_q_sell, step=1.0, format="%.2f")
        q_exw  = st.number_input(f"Cost of goods — EXW ({st.session_state.config['currency']})", min_value=0.0, value=default_q_exw, step=1.0, format="%.2f")

        # Shipment type
        ship_type = st.selectbox("Shipment type", ["LCL", "20ft", "40ft", "40HC"], index=default_ship_type_idx)

        # --- LCL inputs (per CBM) ---
        if ship_type == "LCL":
            unit_volume_m3 = st.number_input("Unit volume (m³)", min_value=0.0001, value=default_unit_volume_m3, step=0.001, format="%.4f",
                                             help="Volume per unit including packaging.")
            lcl_rate_per_cbm = st.number_input(f"LCL rate (per CBM, {st.session_state.config['currency']})",
                                               min_value=0.0, value=default_lcl_rate_per_cbm, step=1.0, format="%.2f")
            # For LCL we ignore 'quote type' and use per-CBM rate
            q_quote_type = "Per unit (derived)"
            q_freight_quote = 0.0
            q_units_per_ctr = None
        else:
            # --- FCL inputs (per container / shipment / unit) ---
            q_quote_type = st.selectbox("Freight quote type", ["Total shipment", "Per container", "Per unit"], index=default_q_quote_type_idx,
                                        help="If 'Per container', set Units per container below.")
            q_freight_quote = st.number_input(f"Freight quote amount ({st.session_state.config['currency']})",
                                              min_value=0.0, value=default_q_freight_quote, step=50.0, format="%.2f")
            # You can estimate this from packing models later; for now user can enter it.
            default_upc = default_q_units_per_ctr if default_q_units_per_ctr else (1000 if ship_type in {"40ft","40HC"} else 600)
            q_units_per_ctr = st.number_input("Units per container (FCL only)",
                                              min_value=1, value=default_upc, step=10)

        # Terms & adders (reuse sidebar config)
        incoterm_q = st.selectbox("Incoterm", ["EXW", "CIF", "DDP"], index=default_incoterm_q_idx,
                                  help="EXW: you pay all logistics; CIF: freight+insurance to port included by seller; DDP: seller covers freight/insurance/duty/inland.")
        cp = st.session_state.config["cost_params"]
        q_ins_pct   = st.number_input("Insurance rate (% of cargo value)", value=default_q_ins_pct, step=0.05, format="%.2f")
        q_duty_pct  = st.number_input("Customs duty (% of CIF value)", value=default_q_duty_pct, step=0.1, format="%.2f")
        q_inland    = st.number_input(f"Inland/port handling per shipment ({st.session_state.config['currency']})", value=default_q_inland, step=10.0, format="%.2f")
        q_other_u   = st.number_input(f"Other fees per unit ({st.session_state.config['currency']})", value=default_q_other_u, step=0.1, format="%.2f")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Handle save button click
        if save_button_qo:
            state_data = {
                "q_product": q_product,
                "q_qty": q_qty,
                "q_sell": q_sell,
                "q_exw": q_exw,
                "ship_type": ship_type,
                "q_quote_type": q_quote_type if 'q_quote_type' in locals() else None,
                "q_freight_quote": q_freight_quote if 'q_freight_quote' in locals() else None,
                "q_units_per_ctr": q_units_per_ctr if 'q_units_per_ctr' in locals() else None,
                "unit_volume_m3": unit_volume_m3 if 'unit_volume_m3' in locals() else None,
                "lcl_rate_per_cbm": lcl_rate_per_cbm if 'lcl_rate_per_cbm' in locals() else None,
                "incoterm_q": incoterm_q,
                "q_ins_pct": q_ins_pct,
                "q_duty_pct": q_duty_pct,
                "q_inland": q_inland,
                "q_other_u": q_other_u,
                "config": st.session_state.config.copy(),
                "tab": "Quick Order"
            }
            save_current_state("Quick Order", state_data, save_name_qo if save_name_qo else None)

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
