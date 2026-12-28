# Car Price Predictor

A simple Flask web application that predicts the resale price of used cars in India using a trained machine learning model.

## Features
- Web form with dropdowns dynamically loaded from `options.json`
- Predicts estimated resale price in INR (`₹`) based on car specifications
- Handles 2020 dataset staleness with an age-adjusted year offset and inflation scaling (`1.25x`)

## Tech Stack
- **Backend:** Python, Flask
- **ML / Data:** scikit-learn, pandas, joblib
- **Frontend:** Inline HTML forms served via Flask

## Project Structure
```
Car_price_predictor/
├── app.py                # Single-file Flask app and HTML form
├── car_price_model.pkl   # Trained regression model
├── options.json          # Unique categorical values for dropdowns
├── experiments.ipynb     # Data preprocessing, training, and experiments
└── .gitignore
```
