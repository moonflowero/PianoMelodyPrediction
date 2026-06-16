import numpy as np
import librosa
import os

# Configuration
NSYNTH_PATH = "nsynth-valid/audio" # Folder containing NSynth piano files
GARAGEBAND_PATH = "split_notes"   # Folder containing GarageBand recordings
SR = 22050
N_MFCC = 13

# Note to MIDI Mapping
note_to_midi = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}

def get_midi_from_name(filename):
    """Extracts MIDI number from a filename like 'C#3.wav'"""
    name = filename.replace('.wav', '').replace(' ', '').strip()
    note_part, octave_part = name[:-1], name[-1]
    return (int(octave_part) + 1) * 12 + note_to_midi[note_part]

def extract_features(audio, sr):
    """Combines MFCC (timbre) and Chroma (pitch) for robust recognition"""
    
    # PADDING FIX FOR SHORT AUDIO FILES
    MIN_LENGTH = 4096
    if len(audio) < MIN_LENGTH:
        audio = librosa.util.pad_center(data=audio, size=MIN_LENGTH)

    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_cqt(y=audio, sr=sr).T, axis=0)
    
    return np.concatenate((mfcc, chroma)) # 13 + 12 = 25 features

X, y = [], []
"""
# 1. NSYNTH DATA PROCESSING (ONLY THIS IS ACTIVE)
if os.path.exists(NSYNTH_PATH):
    print("Loading NSynth data (Ablation Study Mode - No GarageBand)...")
    for file in os.listdir(NSYNTH_PATH):
        if file.endswith(".wav"):
            try:
                midi_no = int(file.split("-")[1])
                if 48 <= midi_no <= 83: # Range C3 to B5
                    path = os.path.join(NSYNTH_PATH, file)
                    audio, _ = librosa.load(path, sr=SR, duration=1.0)
                    features = extract_features(audio, SR)
                    X.append(features)
                    y.append(midi_no - 48)
            except: 
                continue
"""
# 2. GARAGEBAND DATA PROCESSING (DISABLED FOR ABLATION STUDY)

if os.path.exists(GARAGEBAND_PATH):
    print("Processing GarageBand data according to your specific timbre...")
    for file in os.listdir(GARAGEBAND_PATH):
        if file.endswith(".wav"):
            path = os.path.join(GARAGEBAND_PATH, file)
            audio, _ = librosa.load(path, sr=SR, duration=1.0)
            midi_no = get_midi_from_name(file) - 48
            
            for _ in range(50): 
                noise = np.random.randn(len(audio)) * 0.002
                aug_audio = audio * np.random.uniform(0.8, 1.2) + noise
                
                features = extract_features(aug_audio, SR)
                X.append(features)
                y.append(midi_no)


# Convert to numpy arrays
X, y = np.array(X), np.array(y)

# Calculate Mean and Standard Deviation for Z-Score Normalization
X_mean, X_std = np.mean(X, axis=0), np.std(X, axis=0) + 1e-8

# Shuffle the dataset
indices = np.random.permutation(len(X))

# Save the garageband data and normalization parameters
np.savez('piano_garageband_data.npz', X=X[indices], y=y[indices], X_mean=X_mean, X_std=X_std)

print(f"Finished! Total {len(X)} samples are ready (Garageband ONLY).")