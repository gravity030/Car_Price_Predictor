import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder
from sklearn.impute import SimpleImputer
import re


#reading data
data1=pd.read_csv('data\Car details v3.csv')
data=data1.copy()
# print(data.head(),data.columns)


#cleaning ownership
data["owner"] = data["owner"].str.replace(r"\s+", "", regex=True)
data['owner']=data.owner.str.replace(r'(O|o){1}wner','',regex=True)

#cleaning max_power
data["max_power"] = data["max_power"].str.replace(r"\s+", "", regex=True)
data['max_power']=data.max_power.str.replace(r'bhp','',regex=True)
data.max_power=pd.to_numeric(data.max_power,errors='coerce')

#cleaning engine
data['engine']=data.engine.str.replace(r' ','',regex=True)
data['engine']=data.engine.str.replace(r'CC','',regex=True)
data.engine=pd.to_numeric(data.engine,errors='coerce')
print(data.head())
print(data.info())
