import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

data = pd.read_csv("house_data.csv")

X = data[['Area','Bedrooms','Age','LocationScore']]
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=200, random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

results = {
    "Linear Regression": {
        "MAE": mean_absolute_error(y_test, lr_pred),
        "R2": r2_score(y_test, lr_pred)
    },
    "Random Forest": {
        "MAE": mean_absolute_error(y_test, rf_pred),
        "R2": r2_score(y_test, rf_pred)
    }
}

bundle = {
    "lr": lr,
    "rf": rf,
    "metrics": results,
    "X_test": X_test,
    "y_test": y_test,
    "rf_pred": rf_pred
}

pickle.dump(bundle, open("model_bundle.pkl", "wb"))

print("✅ Models trained successfully!")
print(results)