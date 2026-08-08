from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

print("Loading a data set:")

data = fetch_california_housing()

# feature here
x = pd.DataFrame(data.data, columns=data.feature_names)
# actual target value
y = data.target

print(f"Total records {x.shape[0]}")

# 80% for training
# 20% for testing
X_train, X_test, y_train, y_test = train_test_split(x,y, test_size=0.2,random_state=42)

# Training a Model
        
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42   
)

# given data and predication internal know
model.fit(X_train, y_train)

y_predication = model.predict(X_test)
mae = mean_absolute_error(y_test, y_predication)
r2 = r2_score(y_test, y_predication)

print(f"Avg Error: ${mae*100000:,.0f}") # after no's after .

joblib.dump(model, "house_model.joblib")
joblib.dump(list(x.columns), "house_features.joblib")

