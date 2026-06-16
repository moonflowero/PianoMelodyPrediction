Piano Melody Recognition: Audio-to-MIDI Conversion using a Custom MLP and Feature Fusion 

1. Data Set Used (Comparative Approach)
To analyze the impact of data distribution on model generalization, I structured my project around a comparative dataset approach. I trained and tested the model under two distinct dataset scenarios independently.
Dataset A (Target Domain / GarageBand): Individual note recordings from GarageBand (C3 to B5). To prevent simple memorization, I applied Stochastic Data Augmentation by replicating these notes 50 times with added random white noise and volume scaling (0.8x to 1.2x).
Dataset B (Universal Domain / NSynth): I used the NSynth Dataset to teach the model general acoustic and electronic piano characteristics across different pitches (C3 to B5).
Preprocessing: All audio data in both scenarios was standardized using Z-Score Normalization before training.

2. Methods Used (Feature Engineering & Custom Neural Network) 
I implemented a fully custom MLP using NumPy, including forward propagation, backpropagation, and gradient descent. 
Feature Fusion (Audio Processing): To solve the common issue of confusing semitones (e.g., C4 vs. C#4), I extracted two complementary features. I used 13-dimensional MFCCs to capture the timbre (instrument character) and 12-dimensional Chroma CQT to capture the exact pitch class. These were concatenated into a 25-dimensional super-vector.
Model Architecture: The model uses a deep MLP architecture with two hidden layers (512 and 256 units), enabling progressive feature abstraction and compression from the 25-dimensional input space to the final 36-class output space.  25 (Input) → 512 (Hidden 1) → 256 (Hidden 2) → 36 (Output classes).
Learning Algorithm: The network uses ReLU activation functions for hidden layers and Softmax for the output. It was trained using Mini-Batch Gradient Descent (Batch Size: 64) and Backpropagation via the Chain Rule to minimize the Cross-Entropy Loss over 5000 epochs. Rule based onset detection (finding note start times) was handled dynamically using librosa (delta=0.08).
3. Results & Interpretations (Comparative Analysis)
To interpret the effect of the data on the model's performance, I tested the network under two different dataset scenarios: 
Scenario A: GarageBand Only (In-Domain Training)
Result: The model successfully transcribed the moonlight.wav file with extremely high confidence rates (ranging from 93% to 100%, mostly averaging above 98%). All of the notes were correctly predicted.
Interpretation: While the output is perfect, this suggests possible overfitting and strong source dependency. Since the training data and the test audio both originated from the exact same digital synthesizer (GarageBand), the model simply memorized this specific timbre. It lacks generalization and would likely fail on a real acoustic piano recording.
Scenario B: NSynth Only (Domain Shift)
Result: When trained exclusively on the universal NSynth dataset (3233 samples) and tested on the digital moonlight.wav file, the performance significantly deteriorated. The model suffered a severe confidence drop on semitones (e.g., C#4 predictions fell from 98% to 51%-78%). Furthermore, it made octave errors (predicting C3 instead of C4, and C#3 instead of C#4). The 23rd, 24th and  27th notes are wrong. I observed an 11% false prediction rate.
Interpretation: This proves the occurrence of a Domain Shift. The model learned the general acoustic resonance of a piano but was unable to perfectly adapt to the sharp digital timbre of the test file, leading to confusion in harmonic overtones. Overall the final result is enough to decide whether it is the moonlight sonata or not, so we succeeded.
