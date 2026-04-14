import numpy as np
from tensorflow.keras.models import load_model
from preprocess import preprocess_image

model = load_model("models/medical_model.h5")

def predict(img_path):
    img = preprocess_image(img_path)
    prediction = model.predict(img)

    classes = ["Normal", "Disease"]

    return classes[np.argmax(prediction)]