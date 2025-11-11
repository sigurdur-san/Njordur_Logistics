import json
import os
import pandas as pd
import numpy as np

REQUIRED_COLS = [
    "product_name","exw_cost","sell_price","unit_weight_kg","unit_volume_m3",
    "units_per_shipment","shipment_mode","distance_km"
]

def ensure_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    return missing

def validate_positive(x):
    try:
        return float(x) >= 0
    except Exception:
        return False

def default_emission_factors():
    # kg CO2e per ton-km or per unit where relevant (simple, editable defaults)
    return {
        "sea_kgco2_per_ton_km": 0.010,     # container ship
        "air_kgco2_per_ton_km": 0.600,     # air freight (wide range; make editable)
        "road_kgco2_per_ton_km": 0.090,    # trucking
        "rail_kgco2_per_ton_km": 0.030,    # rail
        "port_handling_kgco2_per_shipment": 50.0  # lump-sum per shipment (editable)
    }

def default_cost_params():
    return {
        "insurance_rate_pct": 1.0,          # % of cargo value
        "port_handling_per_shipment": 250.0, # currency
        "customs_duty_pct": 0.0,             # % of CIF
        "other_fees_per_unit": 0.0           # currency
    }

def fmt_money(x, currency="EUR"):
    if x is None or np.isnan(x):
        return ""
    symbol = {"EUR":"€","USD":"$","ISK":"ISK ","GBP":"£"}.get(currency, "")
    return f"{symbol}{x:,.2f}"

def fmt_pct(x):
    if x is None or np.isnan(x):
        return ""
    return f"{x*100:.2f}%"

def co2_for_mode(weight_ton, distance_km, mode, ef):
    per_tkm = {
        "sea": ef["sea_kgco2_per_ton_km"],
        "air": ef["air_kgco2_per_ton_km"],
        "road": ef["road_kgco2_per_ton_km"],
        "rail": ef["rail_kgco2_per_ton_km"]
    }.get(str(mode).lower(), ef["sea_kgco2_per_ton_km"])
    return weight_ton * distance_km * per_tkm

def co2_estimate(df: pd.DataFrame, emission_factors: dict):
    out = df.copy()
    # shipment-level
    out["shipment_weight_ton"] = (out["unit_weight_kg"].astype(float) * out["units_per_shipment"].astype(float)) / 1000.0
    out["co2e_freight"] = out.apply(lambda r: co2_for_mode(r["shipment_weight_ton"], float(r["distance_km"]), r["shipment_mode"], emission_factors), axis=1)
    out["co2e_handling"] = emission_factors.get("port_handling_kgco2_per_shipment", 0.0)
    out["co2e_per_shipment"] = out["co2e_freight"] + out["co2e_handling"]
    out["co2e_per_unit"] = out["co2e_per_shipment"] / out["units_per_shipment"].replace(0, np.nan)
    return out

def compute_landed_costs(df: pd.DataFrame, currency: str, cost_params: dict):
    out = df.copy()
    # freight_per_shipment must be provided or zero; allow user to include it in uploaded sheet, else default 0
    if "freight_per_shipment" not in out.columns:
        out["freight_per_shipment"] = 0.0
    # Basic components
    out["exw_cost"] = out["exw_cost"].astype(float)
    out["sell_price"] = out["sell_price"].astype(float)
    out["freight_per_unit"] = out["freight_per_shipment"].astype(float) / out["units_per_shipment"].replace(0, np.nan).astype(float)
    cargo_value_per_unit = out["exw_cost"]
    cif_per_unit = cargo_value_per_unit + out["freight_per_unit"] + (cost_params["insurance_rate_pct"]/100.0)*cargo_value_per_unit
    duty_per_unit = (cost_params["customs_duty_pct"]/100.0) * cif_per_unit
    other_fees = float(cost_params["other_fees_per_unit"])
    port_handling_unit = float(cost_params["port_handling_per_shipment"]) / out["units_per_shipment"].replace(0, np.nan).astype(float)

    out["landed_cost_per_unit"] = cargo_value_per_unit + out["freight_per_unit"] + (cost_params["insurance_rate_pct"]/100.0)*cargo_value_per_unit + duty_per_unit + other_fees + port_handling_unit
    out["unit_margin"] = out["sell_price"] - out["landed_cost_per_unit"]
    out["unit_margin_pct"] = out["unit_margin"] / out["sell_price"].replace(0, np.nan)

    return out

def compute_break_even_freight(exw_cost, sell_price, units_per_shipment,
                               insurance_rate_pct, customs_duty_pct, other_fees_per_unit, target_margin_pct):
    # Solve for freight_per_shipment that yields target margin
    # target: unit_margin = target_margin_pct * sell_price
    # unit_margin = sell_price - (exw + freight_unit + insurance*exw + duty + other + port_handling_unit)
    # We DON'T include port handling here (shipment-level exogenous). Keep user to add via config or freight line if needed.
    if units_per_shipment <= 0:
        return 0.0
    target_unit_margin = (target_margin_pct/100.0) * sell_price
    insurance_unit = (insurance_rate_pct/100.0) * exw_cost
    # duty is on CIF (exw + freight_unit + insurance_unit)
    # Let x = freight_unit. duty = duty_pct * (exw + x + insurance_unit)
    # unit_cost = exw + x + insurance_unit + duty + other
    # sell_price - unit_cost = target_unit_margin
    # sell_price - [exw + x + insurance_unit + duty_pct*(exw + x + insurance_unit) + other] = target_unit_margin
    # sell_price - [ (exw + insurance_unit)*(1 + duty_pct) + x*(1 + duty_pct) + other ] = target_unit_margin
    # => x*(1 + duty_pct) = sell_price - target_unit_margin - other - (exw + insurance_unit)*(1 + duty_pct)
    duty_mult = 1.0 + (customs_duty_pct/100.0)
    rhs = sell_price - target_unit_margin - other_fees_per_unit - (exw_cost + insurance_unit)*duty_mult
    x_unit = rhs / duty_mult
    freight_per_shipment = max(0.0, x_unit * units_per_shipment)
    return float(freight_per_shipment)

def compute_margin_density_index(df: pd.DataFrame):
    # Margin per m3 is the business KPI we've used: unit_margin / unit_volume_m3
    # protect against zeros
    vol = df["unit_volume_m3"].replace(0, np.nan).astype(float)
    mdi = df["unit_margin"] / vol
    # Replace inf/nan with 0
    mdi = mdi.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return mdi

def save_user_config(config: dict, path=".user_config.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

def load_user_config(path=".user_config.json"):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None