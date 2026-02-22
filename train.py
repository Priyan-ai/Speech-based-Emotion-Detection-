import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ===============================
# LOAD DATA
# ===============================
X = np.load("features.npy")
y = np.load("labels.npy")

print("Feature Shape:", X.shape)
print("Labels Shape:", y.shape)

# ===============================
# TRAIN TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===============================
# RESHAPE FOR LSTM
# LSTM expects 3D input: (samples, timesteps, features)
# ===============================
X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

# ===============================
# ONE-HOT ENCODE LABELS
# ===============================
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# ===============================
# BUILD LSTM MODEL
# ===============================
model = Sequential()

model.add(LSTM(128, return_sequences=True, input_shape=(1, X.shape[1])))
model.add(LSTM(64))
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(Dense(y_train.shape[1], activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

model.summary()

# ===============================
# TRAIN MODEL
# ===============================
history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_data=(X_test, y_test))

# ===============================
# EVALUATE MODEL
# ===============================
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ===============================
# SAVE MODEL
# ===============================
model.save("emotion_lstm_model.h5")
print("Model Saved Successfully!")
