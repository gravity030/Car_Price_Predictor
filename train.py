import json
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBRegressor

# 1. Read data
data1 = pd.read_csv("data/Car details v3.csv")
data = data1.copy()

# 2. Separate target
y = data["selling_price"]
data = data.drop("selling_price", axis=1)

# 3. Clean text columns
data["owner"] = data["owner"].str.replace(r"\s+", "", regex=True)
data["owner"] = data["owner"].str.replace(r"(O|o){1}wner", "", regex=True)

data["max_power"] = data["max_power"].str.replace(r"\s+", "", regex=True)
data["max_power"] = data["max_power"].str.replace(r"bhp", "", regex=True)
data["max_power"] = pd.to_numeric(data["max_power"], errors="coerce")

data["engine"] = data["engine"].str.replace(r" ", "", regex=True)
data["engine"] = data["engine"].str.replace(r"CC", "", regex=True)
data["engine"] = pd.to_numeric(data["engine"], errors="coerce")

data["mileage"] = data["mileage"].str.replace(r" ", "", regex=True)
data["mileage"] = data["mileage"].str.replace(r"kmpl", "", regex=True)
data["mileage"] = data["mileage"].str.replace(r"km/kg", "", regex=True)
data["mileage"] = pd.to_numeric(data["mileage"], errors="coerce")

# 4. Extract car company and model name, drop torque
data["car_company"] = data["name"].str.split().str[0]
data["name"] = data["name"].str.split().str[1]
data = data.drop("torque", axis=1)

# Check null columns
cols = [col for col in data.columns if data[col].isnull().any()]
print("Columns with nulls:", cols)

# 5. Ensure string columns have consistent dtype
cols_str = [col for col in data.columns if data[col].dtype == "object"]
for i in cols_str:
    data[i] = data[i].astype("str")

print(data.info())

# 6. Group columns by type and cardinality
cols_str = [col for col in data.columns if data[col].dtype == "str"]
low_card_cols = [col for col in cols_str if data[col].nunique() < 10]
high_card_cols = [col for col in cols_str if data[col].nunique() >= 10]
cols_num = [
    col for col in data.columns if data[col].dtype in ("float64", "int64")
]

# 7. Preprocessing pipelines
prep_low = Pipeline(steps=[
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
])

prep_high = Pipeline(steps=[
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
])

preprocess = ColumnTransformer(transformers=[
    ("num", SimpleImputer(strategy="median"), cols_num),
    ("high", prep_high, high_card_cols),
    ("low", prep_low, low_card_cols),
])

pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", XGBRegressor(random_state=0)),
])

# 8. Split data
X_train, X_test, y_train, y_test = train_test_split(
    data, y, test_size=0.2, random_state=0
)

# 9. Hyperparameter search
param_dist = {
    "model__n_estimators": [200, 400, 500, 600, 800],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_depth": [3, 4, 5],
    "model__subsample": [0.6, 0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.6, 0.7, 0.8, 0.9],
}

search = RandomizedSearchCV(
    pipe,
    param_distributions=param_dist,
    n_iter=50,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=0,
    n_jobs=-1,
)

search.fit(X_train, y_train)
print("Best CV MAE (₹):", -search.best_score_)
print("Best params:", search.best_params_)

best_model = search.best_estimator_

# 10. Evaluate
test_preds = best_model.predict(X_test)
train_preds = best_model.predict(X_train)

print("Test MAE (₹):", mean_absolute_error(y_test, test_preds))
print("Test R2:", r2_score(y_test, test_preds))
print("Train R2:", r2_score(y_train, train_preds))

# 11. Save model and dropdown options for Flask
joblib.dump(best_model, "car_price_model.pkl")

options = {
    "car_company": sorted(data["car_company"].unique().tolist()),
    "name": sorted(data["name"].unique().tolist()),
    "fuel": sorted(data["fuel"].unique().tolist()),
    "seller_type": sorted(data["seller_type"].unique().tolist()),
    "transmission": sorted(data["transmission"].unique().tolist()),
    "owner": sorted(data["owner"].unique().tolist()),
}
with open("options.json", "w") as f:
    json.dump(options, f)

print("Saved car_price_model.pkl and options.json")