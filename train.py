import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression


df = pd.read_csv("Data.csv")

x = df[["hours"]]
y = df["marks"]

model = LinearRegression()

model.fit(x,y)

# joblib is save the model in model.pkl file me automatically
# dump mean save karna
joblib.dump(model,"model.pkl")

print("model trained Successfully!")
