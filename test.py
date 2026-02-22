import os
import argparse
import librosa
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# Check required files
MODEL_PATH = "emotion_lstm_model.h5"
LABELS_PATH = "labels.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Run `train.py` after creating features/labels with `dataset/preprocess.py`.")
if not os.path.exists(LABELS_PATH):
    raise FileNotFoundError(f"Label encoder not found: {LABELS_PATH}. Run `dataset/preprocess.py` to generate it.")

# Load model and labels
model = load_model(MODEL_PATH)
le = pickle.load(open(LABELS_PATH, "rb"))

def extract_features(file):
    audio, sr = librosa.load(file, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)

    mfcc = np.mean(mfcc.T, axis=0)
    chroma = np.mean(chroma.T, axis=0)
    mel = np.mean(mel.T, axis=0)

    return np.hstack((mfcc, chroma, mel))

# Test audio file
parser = argparse.ArgumentParser(description='Predict emotion from audio file')
parser.add_argument('--file', '-f', default='dataset/CREMA-D/1074_IEO_HAP_MD.wav', 
                    help='Path to a WAV file (default: dataset/CREMA-D/1074_IEO_HAP_MD.wav)')
args = parser.parse_args()

file = args.file
if not os.path.exists(file):
    raise FileNotFoundError(f"Audio file not found: {file}. Provide a valid path with --file.")

try:
    feat = extract_features(file)
except Exception as e:
    raise RuntimeError(f"Failed to extract audio features from {file}: {e}")
feat = feat.reshape(1,1,feat.shape[0])

pred = model.predict(feat)
emotion = le.inverse_transform([np.argmax(pred)])

print("Predicted Emotion:", emotion[0])
