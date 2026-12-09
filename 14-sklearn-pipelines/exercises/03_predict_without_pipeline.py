
import pickle
import numpy as np
from pathlib import Path

# Locate project directories
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load previously saved encoders and classifier
with open(MODEL_DIR / "ohe_sex.pkl", "rb") as file:
    ohe_sex = pickle.load(file)

with open(MODEL_DIR / "ohe_embarked.pkl", "rb") as file:
    ohe_embarked = pickle.load(file)

with open(MODEL_DIR / "clf.pkl", "rb") as file:
    clf = pickle.load(file)

# Assume user input:
# Pclass / gender / age / SibSp / Parch / Fare / Embarked
test_input = np.array(
    [2, "male", 31.0, 0, 0, 10.5, "S"],
    dtype=object
).reshape(1, 7)

print("Original Passenger Input:")
print(test_input)

# Encode gender
test_input_sex = ohe_sex.transform(
    test_input[:, 1].reshape(1, 1)
)

# Encode Embarked
test_input_embarked = ohe_embarked.transform(
    test_input[:, -1].reshape(1, 1)
)

# Extract age
test_input_age = test_input[:, 2].reshape(1, 1)

# Combine features in the same order used during training
test_input_transformed = np.concatenate(
    (
        test_input[:, [0, 3, 4, 5]],
        test_input_age,
        test_input_sex,
        test_input_embarked
    ),
    axis=1
)

print("\nTransformed Passenger Input:")
print(test_input_transformed)

print("\nTransformed Input Shape:")
print(test_input_transformed.shape)

# Make prediction
prediction = clf.predict(test_input_transformed)

print("\nPrediction:", prediction[0])

if prediction[0] == 1:
    print("The passenger is predicted to survive.")
else:
    print("The passenger is predicted not to survive.")
