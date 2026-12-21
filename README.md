# Car Price Prediction

A Streamlit app that estimates a car's price from its specifications. The project uses the car price assignment dataset and a linear regression model with standardized numeric features.

## Run locally

```powershell
cd rsquare_adjusted
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The CSV file must remain beside `app.py`.

## Files

- `app.py` — Streamlit prediction interface
- `comparison.py` — compares feature selection and regression approaches
- `simple_train_rsquared.py` — simpler model training and R-squared example
- `CarPrice_Assignment.csv` — model dataset
- `requirements.txt` — Python dependencies
