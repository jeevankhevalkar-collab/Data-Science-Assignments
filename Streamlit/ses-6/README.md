# Two Wheeler Price Prediction

A Streamlit app that predicts the resale price of a two-wheeler using a Random Forest Regressor.

## Project files

- `train_model.py` - trains and saves the model
- `app.py` - Streamlit prediction app
- `two_wheeler_model.pkl` - generated model file
- `model_features.pkl` - generated feature list
- `feature_medians.pkl` - generated numeric fill values
- `requirements.txt` - Python dependencies

## Dataset

Place your training CSV in this project folder. The training script looks for these fields (common aliases are also supported):

- `age`
- `km_driven`
- `engine_cc`
- `owner`
- `price` (target)

## Run locally

```bash
python -m venv fresh_env
```

Windows PowerShell:

```powershell
.resh_env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

## Test input

- Bike age: 3 years
- Kilometers driven: 15000
- Engine: 150 CC
- Owners: 1

The app shows the predicted price and a likely range based on the 10th and 90th percentiles of predictions from the Random Forest trees.

## Streamlit Community Cloud

Push the project to GitHub. In Streamlit Community Cloud choose the repository, branch `main`, and main file `app.py`. Add the deployed URL here after deployment.

Live app: Add your Streamlit Community Cloud URL here.
