import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

df = pd.read_csv("students.csv")

X = df[["age", "study_hours", "attendance_rate"]]
y = df["score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

joblib.dump(model, "student_score_model.pkl")
joblib.dump(y_test, "y_test.pkl")
joblib.dump(X_test, "X_test.pkl")





