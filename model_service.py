import numpy as np
import joblib
from tensorflow.keras.models import load_model

model = load_model("iris_model.keras")
scaler = joblib.load("scaler.pkl")

CLASS_NAMES = [
    "Ирис щетинистый (Iris setosa)",
    "Ирис разноцветный (Iris versicolor)",
    "Ирис виргинский (Iris virginica)"
]

def predict_iris(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float) -> str:
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features_scaled = scaler.transform(features)
    probabilities = model.predict(features_scaled, verbose=0)
    class_index = int(np.argmax(probabilities, axis=1)[0])
    return CLASS_NAMES[class_index]