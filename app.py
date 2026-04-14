from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

app = Flask(__name__)

# Load model
model = load_model("models/medical_model.h5")

# Classes
classes = ["Normal", "Pneumonia"]

def preprocess(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    
    filepath = os.path.join("uploads", file.filename)
    file.save(filepath)

    img = preprocess(filepath)
    prediction = model.predict(img)
    result = classes[np.argmax(prediction)]

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)