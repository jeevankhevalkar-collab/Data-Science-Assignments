# Data Science Assessment M9-A1

This folder contains solutions for Sections A, B, C and D.

## Setup
Use Python 3.10 or 3.11 recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run in this order
1. Generate the delivery-time regression model:
   `python train_delivery_model.py`
2. Train the demand ANN, save `demand_model.keras`, and create training history:
   `python train_demand_model.py`
3. Run Task 1:
   `python -m streamlit run task1_delivery_dashboard.py`
4. Run Task 2:
   `python -m streamlit run task2_delivery_prediction.py`
5. Run Task 4:
   `python -m streamlit run task4_demand_inference.py`
6. Run the mini capstone:
   `python -m streamlit run capstone_app.py`

For the capstone, Streamlit creates the pages from the `pages/` folder automatically.

## Sample data
`sample_delivery_data.csv` is included for testing Task 1 and the capstone.

## Important
- Run `train_delivery_model.py` before Task 2.
- Run `train_demand_model.py` before Task 4 and the capstone.
- The ANN tasks require TensorFlow. If TensorFlow is not installed, install it using the version compatible with your Python version. Python 3.10 or 3.11 is recommended.
- The dataset is synthetic and created for assessment practice. It is not real business data.
