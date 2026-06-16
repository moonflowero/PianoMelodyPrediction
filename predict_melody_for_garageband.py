import numpy as np
import librosa
from midiutil import MIDIFile #Writing the result to a .mid file

def extract_features(audio, sr): #Feature Extraction
    """Combines MFCC (timbre) and Chroma (pitch) for prediction"""
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_cqt(y=audio, sr=sr).T, axis=0)
    return np.concatenate((mfcc, chroma)) #25-dimensional feature

def predict():
    try:
        weights = np.load('trained_weights_garageband.npz') #Uploading the model
    except: 
        return print("Error: trained_weights.npz not found!")

    audio, sr = librosa.load("moonlight.wav", sr=22050) #Sound Upload
    
    # Onset detection with ghost-note filtering , It finds the moments when the notes begin
    onsets = librosa.onset.onset_detect(y=audio, sr=sr, backtrack=True, units='time', delta=0.08, wait=30)
    #backtrack=True→ it moves the start back a little (for better timing)
    #delta=0.08→ sensitivity (smaller = more notes)
    #wait=30→ filters very similar notes

    #Creating MIDI
    midi_out = MIDIFile(1) #1 track
    midi_out.addTempo(0, 0, 60) #tempo = 60 BPM
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] #MIDI → human-readable musical notation

    print(f"\n=== GENERAL ANALYSIS STARTED ({len(onsets)} NOTES DETECTED) ===\n")
    for i, t in enumerate(onsets): #Main loop (for each note)
        start_idx = int(t * sr)
        chunk = audio[start_idx : start_idx + int(0.3 * sr)] #from each note: We're getting a 0.3 second clip. 💡 Why? The model was trained with short segments.
        if len(chunk) < 500: continue #Discard the ones that are too short.
        
        # Feature Extraction (25 dimensions)
        features = extract_features(chunk, sr)
        X = (features - weights['X_mean']) / weights['X_std'] #Feature + Normalize
        
        # Forward pass (Model Inference)
        a1 = np.maximum(0, np.dot(X, weights['W1']) + weights['b1'])
        a2 = np.maximum(0, np.dot(a1, weights['W2']) + weights['b2'])
        out = np.dot(a2, weights['W3']) + weights['b3']
        prob = np.exp(out - np.max(out)) / np.sum(np.exp(out - np.max(out))) #Softmax
        
        #Prediction
        idx = np.argmax(prob) #Model: Predicts 0–35 and we add 48 and convert it to real MIDI.
        midi_no = idx + 48 # Base MIDI number
        
        # --- GENERAL OCTAVE PROTECTION ---
        # Prevents high harmonic overtones without hardcoding the song key
        if midi_no >= 72: # If C5 or higher, drop one octave down
            midi_no -= 12
        # ---------------------------------
         #Note Name
        note_name = f"{note_names[midi_no%12]}{(midi_no//12)-1}" #MIDI → like "C4"
        confidence = np.max(prob) * 100 #How confident is the model?
        print(f"Note {i+1}: {note_name} ({confidence:.1f}%)")
        midi_out.addNote(0, 0, midi_no, t, 0.5, 100) #Write to MIDI
        #Parameters: track, channel, pitch, start_time, duration, velocity

    #Saving 
    with open("prediction_with_garageband.mid", "wb") as f: #Output:prediction.mid
        midi_out.writeFile(f)
    print("\n=== prediction_with_garageband.mid successfully generated! ===")

if __name__ == "__main__":
    predict()