import joblib
import pandas as pd

model = joblib.load("student_score_model.pkl")

age = int(input("Age: "))
study_hours = float(input("Study hours: "))
attendance_rate = float(input("Attendance rate, for exaple 0.90: "))
                        
new_student = pd.DataFrame({"age": [age],
                            "study_hours": [study_hours],
                            "attendance_rate": [attendance_rate]})


prediction = model.predict(new_student)

print("Predicted score: ", prediction[0])
