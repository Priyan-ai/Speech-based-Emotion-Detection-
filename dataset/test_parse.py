import os

DATASET = r"d:/LSTM/dataset/CREMA-D"

emotion_map_crema = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful"
}

count = 0
skipped = 0
examples = []
for root, _, files in os.walk(DATASET):
    for f in files:
        if not f.lower().endswith('.wav'):
            continue
        emotion = None
        if '-' in f:
            parts = f.split('-')
            if len(parts) > 2:
                code = parts[2]
                # naive check for numeric code
                if code.isdigit():
                    emotion = 'ravdess'
        if emotion is None:
            parts = f.split('_')
            for p in parts:
                if p.upper() in emotion_map_crema:
                    emotion = emotion_map_crema[p.upper()]
                    break
        if emotion is None:
            skipped += 1
            if len(examples) < 5:
                examples.append(f)
        else:
            count += 1

print('Matched:', count)
print('Skipped:', skipped)
print('Sample skipped files:', examples)
