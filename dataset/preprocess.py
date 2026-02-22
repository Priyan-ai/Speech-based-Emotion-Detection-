import os
import argparse
import time
import librosa
import numpy as np
from sklearn.preprocessing import LabelEncoder

# ===============================
# PATH TO DATASET
# ===============================
DATASET_PATH = "dataset/CREMA-D"

# ===============================
# FEATURE EXTRACTION FUNCTION
# ===============================
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3, offset=0.5)

        # MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfcc = np.mean(mfcc.T, axis=0)

        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma = np.mean(chroma.T, axis=0)

        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=sr)
        mel = np.mean(mel.T, axis=0)

        # Combine all features
        return np.hstack((mfcc, chroma, mel))
    
    except Exception as e:
        print("Error processing:", file_path, "->", repr(e))
        return None


# ===============================
# EMOTION LABEL MAPS
# Support both RAVDESS-style (dash-separated) and CREMA-D (underscore-separated) filenames
# ===============================
emotion_map_ravdess = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# CREMA-D uses tokens like NEU, HAP, SAD, ANG, DIS, FEA
emotion_map_crema = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful"
}

# ===============================
# DATA COLLECTION
# ===============================
features = []
labels = []

# Walk the dataset and handle both directory trees and flat directories
for root, _, files in os.walk(DATASET_PATH):
    for i, file in enumerate(files, start=1):
        if not file.lower().endswith('.wav'):
            continue

        file_path = os.path.join(root, file)

        emotion = None

        # RAVDESS-style (dash-separated)
        if '-' in file:
            parts = file.split('-')
            if len(parts) > 2:
                code = parts[2]
                emotion = emotion_map_ravdess.get(code)

        # CREMA-D-style (underscore-separated) or fallback
        if emotion is None:
            parts = file.split('_')
            for p in parts:
                key = p.upper()
                if key in emotion_map_crema:
                    emotion = emotion_map_crema[key]
                    break

        if emotion is None:
            print("Skipping (unknown emotion):", file)
            continue

        # Progress logging
        if i % 100 == 0:
            print(f"Processed {i} files, collected {len(features)} samples so far...")

        feat = extract_features(file_path)
        if feat is not None:
            features.append(feat)
            labels.append(emotion)

        # small sleep yield for responsiveness when printing to console
        if i % 500 == 0:
            time.sleep(0.01)

print("Total samples:", len(features))

# ===============================
# CONVERT TO NUMPY ARRAYS
# ===============================
X = np.array(features)
y = np.array(labels)

# ===============================
# LABEL ENCODING
# ===============================
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Save label encoder
import pickle
pickle.dump(le, open("labels.pkl", "wb"))

# ===============================
# SAVE FEATURES
# ===============================
np.save("features.npy", X)
np.save("labels.npy", y_encoded)

print("Preprocessing Completed!")
print("Feature Shape:", X.shape)
print("Labels Shape:", y_encoded.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess audio dataset')
    parser.add_argument('--dry-run', action='store_true', help='Only parse filenames and report mapping, skip audio extraction')
    args = parser.parse_args()

    if args.dry_run:
        # quick filename-only pass
        cnt = 0
        skipped = 0
        for root, _, files in os.walk(DATASET_PATH):
            for f in files:
                if not f.lower().endswith('.wav'):
                    continue
                emotion = None
                if '-' in f:
                    parts = f.split('-')
                    if len(parts) > 2:
                        code = parts[2]
                        if code in emotion_map_ravdess:
                            emotion = emotion_map_ravdess[code]
                if emotion is None:
                    parts = f.split('_')
                    for p in parts:
                        if p.upper() in emotion_map_crema:
                            emotion = emotion_map_crema[p.upper()]
                            break
                if emotion is None:
                    skipped += 1
                else:
                    cnt += 1
        print(f"Dry run: matched={cnt}, skipped={skipped}")
