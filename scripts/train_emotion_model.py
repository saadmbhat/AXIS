# train_emotion_model.py

import glob
import os

import joblib
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# --- Configuration ---
# IMPORTANT: Update this path to where your RAVDESS 'Actor_XX' folders are located
RAVDESS_DATA_PATH = "D:/New Folder"

# --- 1. Feature Extraction ---
def extract_features(file_path):
    """Loads an audio file and extracts MFCC features."""
    try:
        audio_data, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=40).T, axis=0)
        return mfccs
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# --- 2. Data Loading and Parsing ---
def load_ravdess_data(data_path):
    """Loops through the RAVDESS dataset, extracts features and labels."""
    features = []
    labels = []

    # Use glob to find all .wav files across all actor folders
    for file_path in glob.glob(os.path.join(data_path, "Actor_*/*.wav")):
        filename = os.path.basename(file_path)
        try:
            # The emotion is the 3rd part of the filename (e.g., 03-01-04-...)
            emotion_label = int(filename.split('-')[2])

            # Extract features from the audio file
            mfccs = extract_features(file_path)
            if mfccs is not None:
                features.append(mfccs)
                labels.append(emotion_label)
        except Exception as e:
            print(f"Error parsing filename {filename}: {e}")

    return np.array(features), np.array(labels)

# --- Main Training Workflow ---
if __name__ == "__main__":
    print("Starting RAVDESS data processing...")

    # Load features and labels from the dataset
    X, y = load_ravdess_data(RAVDESS_DATA_PATH)

    if len(X) == 0:
        print("\n!!! ERROR: No data was loaded.")
        print("Please ensure the `RAVDESS_DATA_PATH` variable is set correctly to the folder containing the 'Actor_01', 'Actor_02', etc. directories.")
    else:
        print(f"\nData loaded successfully. Found {len(X)} audio files.")

        # --- 3. Train the Model ---
        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        print(f"Training a RandomForestClassifier on {len(X_train)} samples...")

        # Initialize and train the classifier
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)

        # --- 4. Evaluate the Model ---
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("\nModel training complete.")
        print(f"Accuracy on test data: {accuracy * 100:.2f}%")

        # --- 5. Save the Trained Model ---
        model_filename = "emotion_classifier.joblib"
        joblib.dump(model, model_filename)
        print(f"\nTrained model saved to '{model_filename}'. This will be used by AXIS.")
