
# Step 1 : Import Librarie
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np


#Step 2 : Train Model 
#Train Linear regression
def train_linear_regresssion(X_train,y_train):
    model =LinearRegression()
    model.fit(X_train,y_train)
    return model

#Train decision Tree
def train_Decission_Tree_regresssor(X_train,y_train):
    model =DecisionTreeRegressor(max_depth=5,random_state=42)
    model.fit(X_train,y_train)
    return model

#Train Random forest
def train_random_forest_regressor(X_train,y_train):
    model =RandomForestRegressor(max_depth=6,random_state=42)
    model.fit(X_train,y_train)
    return model

#Step 3 : Evaluate The Model /Model Selection
def model_evoluation(model,X_test,y_test,model_name:str)->dict:
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test,pred)
    rmse = np.sqrt(mean_squared_error(y_test,pred))
    r2_Score = r2_score(y_test,pred)*100

    print(f"\n{model_name} Performance")
    print(f"mae : {mae:.5f}")
    print(f"rmse : {rmse:.2f}")
    print(f"R2 score : {r2_Score:.2f}%")

    return{
        "model_name" :    model_name,
        "mae" : mae,
        "rmse" : rmse,
        "R2 score" : r2_Score
    }