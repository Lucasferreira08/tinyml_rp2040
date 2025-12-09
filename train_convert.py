import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import requests
import io

# 1. Configuration
DATASET_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
MODEL_PATH = "penguin_model_float32.tflite"
HEADER_PATH = "src/model_data.h"

# 2. Load and Preprocess Data
print("Downloading dataset...")
response = requests.get(DATASET_URL)
df = pd.read_csv(io.StringIO(response.text))

# Drop rows with missing values
df.dropna(inplace=True)

# Select features and target
# Features: bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g
X = df[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']].values
y = df['species']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
classes = le.classes_
print(f"Classes: {classes}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Normalize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data shapes:", X_train_scaled.shape, y_train.shape)

# 3. Build and Train Model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(4,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\nTraining model...")
model.fit(X_train_scaled, y_train, epochs=100, batch_size=16, verbose=0)

# 4. Evaluate
loss, acc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nTest Accuracy: {acc*100:.2f}%")

y_pred = np.argmax(model.predict(X_test_scaled), axis=1)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=classes))

# 5. Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open(MODEL_PATH, "wb") as f:
    f.write(tflite_model)

print(f"\nTFLite model saved to {MODEL_PATH}")
print(f"Model size: {len(tflite_model)} bytes")

# 6. Convert to C Header
def hex_to_c_array(data, var_name):
    c_str = ""
    c_str += f"// Auto-generated from {MODEL_PATH}\n"
    c_str += "#include <cstdint>\n\n"
    c_str += f"alignas(16) const unsigned char {var_name}[] = {{\n"
    for i, val in enumerate(data):
        c_str += f"0x{val:02x}, "
        if (i + 1) % 12 == 0:
            c_str += "\n"
    c_str += "};\n\n"
    c_str += f"const unsigned int {var_name}_len = {len(data)};\n"
    return c_str

# Ensure src directory exists
os.makedirs("src", exist_ok=True)

with open(HEADER_PATH, "w") as f:
    f.write(hex_to_c_array(tflite_model, "g_model_data"))

print(f"C header file saved to {HEADER_PATH}")

# 7. Print Scaling Parameters for C++ implementation
print("\nCopy these scaling parameters to your C++ code:")
print(f"Mean: {{ {', '.join([f'{x:.6f}f' for x in scaler.mean_])} }}")
print(f"Scale: {{ {', '.join([f'{x:.6f}f' for x in scaler.scale_])} }}")
