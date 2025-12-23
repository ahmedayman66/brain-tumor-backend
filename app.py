from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from torchvision import transforms
from model import CNN
import os

app = Flask(__name__)
CORS(app)

device = "cpu"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "brain_tumor_model.pth")

model = CNN(in_channels=1, num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def predict_image(img_bytes):
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128,128))
    img = img.reshape(128,128,1)
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        scores = model(img)
        probs = F.softmax(scores, dim=1)
        pred_prob = probs[0][1].item()
        pred_class = "Tumor" if pred_prob > 0.5 else "No Tumor"
        confidence = pred_prob if pred_class=="Tumor" else 1-pred_prob

    return pred_class, confidence

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({"error":"No image uploaded"}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    pred_class, confidence = predict_image(img_bytes)
    
    return jsonify({
        "prediction": pred_class,
        "confidence": round(confidence, 4)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
