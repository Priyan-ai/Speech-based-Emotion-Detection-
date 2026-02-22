from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import librosa
import numpy as np
import pickle
import os
import tempfile
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)
model = load_model("emotion_lstm_model.h5")
le = pickle.load(open("labels.pkl","rb"))

def extract_features(file):
    audio, sr = librosa.load(file, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)

    mfcc = np.mean(mfcc.T, axis=0)
    chroma = np.mean(chroma.T, axis=0)
    mel = np.mean(mel.T, axis=0)

    return np.hstack((mfcc, chroma, mel))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400
        
        file = request.files["audio"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            file.save(tmp_path)
        
        try:
            # Extract features and predict
            feat = extract_features(tmp_path)
            feat = feat.reshape(1, 1, feat.shape[0])
            pred = model.predict(feat, verbose=0)
            emotion = le.inverse_transform([np.argmax(pred)])
            
            return jsonify({"emotion": emotion[0], "confidence": float(np.max(pred))})
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
