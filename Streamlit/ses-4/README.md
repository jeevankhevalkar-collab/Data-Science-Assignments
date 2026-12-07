# Society Power Dashboard

A Streamlit dashboard for monthly electricity consumption and billing across Blocks A–D.

## Setup

```bash
python -m pip install -r requirements.txt
python make_society_power.py
streamlit run app.py
```

The generator creates `society_power.csv` with 24 months (January 2024–December 2025) and 96 block-month records.

## Features

- Interactive Plotly line chart: select units or bill and all blocks or one block.
- Plotly bar chart: total units per block, sorted highest to lowest.
- Native Streamlit area chart: society-wide monthly units.
