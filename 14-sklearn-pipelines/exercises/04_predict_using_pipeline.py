
import pickle
import pandas as pd
from pathlib import Path

# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load the trained Pipeline
with open(MODEL_DIR / "pipe.pkl", "rb") as file:
    pipe = pickle.load(file)

# Passenger input
# Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
test_input = pd.DataFrame(
    [[2, "male", 31.0, 0, 0, 10.5, "S"]],
    columns=[
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked"
    ]
)

print("Passenger Input:")
print(test_input)

# Make prediction directly using the Pipeline
prediction = pipe.predict(test_input)

print("\nPrediction:", prediction[0])

if prediction[0] == 1:
    print("The passenger is predicted to survive.")
else:
    print("The passenger is predicted not to survive.")
