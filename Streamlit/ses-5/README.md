# Two-Wheeler Price Estimator

A Streamlit app that estimates the resale price of a used two-wheeler using a Random Forest model.

## Setup and run

```bash
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Run `train_model.py` first to generate `two_wheeler_model.pkl` in this folder.

## Inputs

- Vehicle age: 1–12 years
- Kilometres driven: 0–90,000
- Engine: 100, 110, 125, 150, 200 or 350 cc
- Previous owners: 1, 2 or 3

The app validates implausible combinations (age above 5 years with fewer than 5,000 km) and handles a missing model file with a clear error message.
