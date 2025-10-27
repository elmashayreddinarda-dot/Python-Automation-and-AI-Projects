# Python Automation and AI Projects

A collection of my projects showcasing skills in Python automation, data analysis, and Artificial Intelligence. This repository serves as the technical portfolio for my larger vision of creating empathetic, intelligent systems.

---

## Featured Projects

### 1. Audio Converter Bot

A practical automation script that batch converts various audio file formats to the standard `.wav` format, utilizing the power of FFmpeg. This project demonstrates core skills in building efficient tools to solve real-world data preparation problems.

**Key Skills Demonstrated:**
*   File system management (`os`)
*   Executing external command-line tools (`subprocess`)
*   Robust error handling (`try...except`)

#### Full Code (`audio_converter_bot.py`):
```python
# --- Audio Converter Bot v1.0 ---
# Author: [Arda]
# Purpose: A simple yet powerful Python script to batch convert audio files 
#          in a source folder to high-quality .wav format.
# Dependencies: Requires FFmpeg to be installed and accessible in the system's PATH.
# -----------------------------------------------------------------------------------

import os
import subprocess

print("--- Audio Converter Bot v1.0 Initializing ---")

# --- CONFIGURATION ---
SOURCE_FOLDER = "audio_to_convert"
DESTINATION_FOLDER = "converted_to_wav"

# --- MAIN PROGRAM ---

if not os.path.exists(DESTINATION_FOLDER):
    os.makedirs(DESTINATION_FOLDER)
    print(f"Created new directory: '{DESTINATION_FOLDER}'")

print(f"\nScanning for audio files in '{SOURCE_FOLDER}'...")

files_to_convert = []
if os.path.isdir(SOURCE_FOLDER):
    for filename in os.listdir(SOURCE_FOLDER):
        if not filename.lower().endswith('.wav'):
            files_to_convert.append(filename)
else:
    os.makedirs(SOURCE_FOLDER)
    print(f"'{SOURCE_FOLDER}' not found. Created a new directory for you. Please add audio files to it.")

if not files_to_convert:
    print("-> No files found to convert in the source folder.")
else:
    print(f"-> Found {len(files_to_convert)} file(s) to convert. Starting process...")
    
    successful_conversions = 0
    for filename in files_to_convert:
        source_path = os.path.join(SOURCE_FOLDER, filename)
        base_name = os.path.splitext(filename)
        destination_path = os.path.join(DESTINATION_FOLDER, base_name + ".wav")
        
        print(f"    -> Converting '{filename}' to '{destination_path}'...")
        
        command = ["ffmpeg", "-i", source_path, destination_path, "-y"]
        
        try:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print("        ... SUCCESS!")
            successful_conversions += 1
        except FileNotFoundError:
            print("\n--- CRITICAL ERROR ---")
            print("FFmpeg command not found. Please ensure FFmpeg is installed and added to your system's PATH.")
            exit()
        except subprocess.CalledProcessError as e:
            print(f"        ... FAILED! FFmpeg Error: {e.stderr.decode()}")

    print(f"\n--- Process Complete ---")
    print(f"Successfully converted {successful_conversions} out of {len(files_to_convert)} files.")
```

---

### 2. Baby Cry Classifier AI (MVP)

A proof-of-concept Machine Learning model to classify real baby cry audio files into basic categories (`hunger`, `tiredness`, `pain`, `not_a_cry`). This is the foundational brain for my "Smart Cradle" project concept.

**Key Skills Demonstrated:**
*   Processing real-world audio data with **Librosa**.
*   Feature extraction (MFCCs) to translate sound into meaningful data.
*   Training a powerful **RandomForest Classifier** with **Scikit-learn**.
*   Scientifically evaluating model performance with metrics like Accuracy, Classification Report, and Confusion Matrix.

#### Full Code (`baby_cry_classifier_mvp.py`):
```python
# --- Baby Cry Classifier AI Brain v1.0 (MVP) ---
# Author: [Arda]
# Purpose: A proof-of-concept Machine Learning model to classify baby cries
#          into basic categories using real audio data.
# Method: Extracts audio features (MFCCs) and trains a RandomForest Classifier.
# -----------------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

print("--- AI Brain v1.0 Initializing ---")

# --- STEP 1: LOADING & PROCESSING REAL-WORLD DATA ---

DATASET_PATH = "baby_cry_dataset_real" 
CATEGORIES = ["hunger", "tiredness", "pain", "not_a_cry"] 

all_features = []
all_labels = []

print(f"\nStep 1: Analyzing audio files from '{DATASET_PATH}'...")

def extract_features(file_path):
    """Extracts a numerical 'fingerprint' (MFCCs) from an audio file."""
    try:
        y, sr = librosa.load(file_path, duration=5)
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_cc=40).T, axis=0)
        return mfccs
    except Exception as e:
        print(f"  -> ERROR: Could not process '{file_path}'. Skipping. Reason: {e}")
        return None

for category in CATEGORIES:
    category_path = os.path.join(DATASET_PATH, category)
    if not os.path.isdir(category_path):
        print(f"  -> WARNING: Directory not found for category '{category}'. Skipping.")
        continue
    for file_name in os.listdir(category_path):
        if file_name.endswith('.wav'):
            file_path = os.path.join(category_path, file_name)
            features = extract_features(file_path)
            if features is not None:
                all_features.append(features)
                all_labels.append(category)

if len(np.unique(all_labels)) < 2 or len(all_features) < 20:
    print("\nERROR: Not enough diverse data to train a model. Please add at least a few .wav files to two or more category folders.")
    exit()

X = np.array(all_features)
y = np.array(all_labels)
print(f"  -> Analysis complete. Extracted fingerprints from {len(X)} audio files.")

# --- STEP 2: TRAINING AND TESTING THE AI MODEL ---

print("\nStep 2: Building and Training the AI Brain...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("  -> AI Brain successfully trained!")

# --- STEP 3: EVALUATING THE RESULTS ---
print("\nStep 3: Evaluating the model's performance...")
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"\n--- FINAL EXAM RESULT ---")
print(f"Overall Accuracy: {accuracy * 100:.2f}%")

print("\nDetailed Report:")
print(classification_report(y_test, predictions, labels=np.unique(y), zero_division=0))

print("\nConfusion Matrix (Error Map):")
conf_matrix = confusion_matrix(y_test, predictions, labels=np.unique(y))
conf_matrix_df = pd.DataFrame(conf_matrix, 
                              index=[c + " (Actual)" for c in np.unique(y)], 
                              columns=[c + " (Predicted)" for c in np.unique(y)])
print(conf_matrix_df)

```
