#used for function call

import joblib #use to store 
from pathlib import Path

from data_preprocessing import vendor_data_load,prepare_features,split_data
from model_evoluation import train_linear_regresssion, train_Decission_Tree_regresssor, train_random_forest_regressor, model_evoluation

def main():
        db_path ="/home/priyanka-sharma/Vendor_Invoice_System/data/inventory.db"
        model_dir=Path("models")
        model_dir.mkdir(exist_ok=True)


        # Prepare data
        df = vendor_data_load(db_path)
        X, y = prepare_features(df)
        X_train, X_test, y_train, y_test = split_data(X, y)

        # Train models
        lr_model = train_linear_regresssion(X_train, y_train)
        dt_model = train_Decission_Tree_regresssor(X_train, y_train)
        rf_model = train_random_forest_regressor(X_train, y_train)

        # Evaluate models
        results = []

        results.append(model_evoluation(lr_model, X_test, y_test, "Linear Regression"))
        results.append(model_evoluation(dt_model, X_test, y_test, "Decision Tree Regression"))
        results.append(model_evoluation(rf_model, X_test, y_test, "Random Forest Regression"))

        # Select best model (lowest MAE)
        best_model_info = min(results, key=lambda x: x["mae"])
        best_model_name = best_model_info["model_name"]
        
        # Select best model (lowest MAE)
        best_model_info = min(results, key=lambda x: x["mae"])
        best_model_name = best_model_info["model_name"]

        best_model = {
            "Linear Regression": lr_model,
            "Decision Tree Regression": dt_model,
            "Random Forest Regression": rf_model
        }[best_model_name]

        # Save best model
        model_path = model_dir / "predict_freight_model.pkl"
        joblib.dump(best_model, model_path)

        
        print(f"\nBest model saved: {best_model_name}")
        print(f"Model path: {model_path}")


if __name__== "__main__":
            main()