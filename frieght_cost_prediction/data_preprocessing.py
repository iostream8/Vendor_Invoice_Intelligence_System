#Step 1 -: import libraries
import pandas as pd
import numpy as np
import sqlite3
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

#Step 2 -: load data from database
def vendor_data_load(db_path: str) :
    conn = sqlite3.connect(db_path)
    query = "SELECT * FROM vendor_invoice"
    df=pd.read_sql_query(query,conn)
    conn.close()
    return df


#Step 3 : Feature Engineering
def prepare_features(df:pd.DataFrame):
   X=df[['Dollars']]
   y=df['Freight']
   return X,y

#Step 4 : split Data
def split_data(X,y,test_size=0.2,random_state=42):
    return train_test_split(
          X,y,test_size=test_size,random_state=random_state
    )