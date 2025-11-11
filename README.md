# Njörður Logistics — Margin Simulator (Streamlit)

This is a local Streamlit app that computes landed costs, margins, CO₂, a margin density index, and break‑even freight for a target margin. It also supports quick scenario comparisons.

## Quick start
```bash
# in a fresh terminal
pip install streamlit pandas numpy
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Input
Upload a CSV/Excel with columns:
- `product_name` (str)
- `exw_cost` (number)
- `sell_price` (number)
- `unit_weight_kg` (number)
- `unit_volume_m3` (number)
- `units_per_shipment` (int)
- `shipment_mode` (sea|air|road|rail)
- `distance_km` (number)
- `freight_per_shipment` (number, optional; defaults to 0)

See `data/sample_product_library.csv` for an example.

## Outputs (per row)
- `landed_cost_per_unit`
- `unit_margin`
- `unit_margin_pct`
- `freight_per_unit`
- `co2e_per_unit`, `co2e_per_shipment`
- `margin_density_index` (margin per m³)
- `breakeven_freight_per_shipment` for a chosen target margin

## Scenario compare
Use the deltas to test what‑ifs (e.g., +€500 per shipment, +€0.20 sell price).

## Config
Edit factors and cost parameters in the sidebar. Click **Save config** to persist into `.user_config.json` and **Load saved** to bring them back later.