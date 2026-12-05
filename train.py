import pandas as pd
from sklearn.ensemble import DesisionTreeClassifier
import joblib

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target" #these are basically the dataset saples from paients that will help support participants diagnoses
]
df = pd.read_csv(url, names=columns, na_values="?").dropna() #pretty sure these ae the colums of the data sets

X = df.drop("target", axis=1)
y = (df["target"] > 0).astype(int)

model = DecisionTreeclassifier(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, "heart_model.pkl")
joblib.dump(list(X.columns), "features.pkl")
print("Done! Both files created.")
