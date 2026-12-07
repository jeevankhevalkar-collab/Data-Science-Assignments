# Gym Churn Predictor

Predicts how likely a gym member is to leave, using age, visits per week, months active and monthly fee.

Live app: ADD YOUR STREAMLIT COMMUNITY CLOUD URL HERE

## Run it on your computer

```
pip install -r requirements.txt
python train_gym_model.py
python run_tests.py
streamlit run app.py
```

Run train_gym_model.py in the same environment you will deploy with, so the saved model matches the scikit-learn version.
