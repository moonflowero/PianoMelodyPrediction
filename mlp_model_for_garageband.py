import numpy as np

# Fix the random seed for reproducible (stable) training results
np.random.seed(42)

class PianoMLP: #Multi-Layer Perceptron (MLP), Input → Hidden1 → Hidden2 → Output
    def __init__(self, input_size, h1, h2, output_size, lr=0.005): #25 features (MFCC + chroma), 512 first hidden layer, 256 second hidden, 36 number of notes (C3–B5)
        self.lr = lr
        self.W1 = np.random.randn(input_size, h1) * np.sqrt(2./input_size) #Special initialization to prevent signal loss in ReLU.
        self.b1 = np.zeros((1, h1))
        self.W2 = np.random.randn(h1, h2) * np.sqrt(2./h1)
        self.b2 = np.zeros((1, h2))
        self.W3 = np.random.randn(h2, output_size) * np.sqrt(2./h2)
        self.b3 = np.zeros((1, output_size))

    #Activation Functions
    def relu(self, x): return np.maximum(0, x) #It nullifies the negatives. Why? fast and the gradient does not disappear.
    def relu_deriv(self, x): return (x > 0).astype(float) #for backprop, positive → 1 negative → 0
    def softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=1, keepdims=True)) #Large numbers → may cause overflow. We stabilize it by maximizing it.
        return e_x / np.sum(e_x, axis=1, keepdims=True) #Output: probability distribution, total = 1

    #Forward Pass
    def forward(self, X):
        #Layer 1
        self.a1 = self.relu(np.dot(X, self.W1) + self.b1) #X: (batch, 25), W1: (25, 512) → Result: (batch, 512)
        #Layer 2
        self.a2 = self.relu(np.dot(self.a1, self.W2) + self.b2) #(batch, 256)
        #Output
        return self.softmax(np.dot(self.a2, self.W3) + self.b3) #(batch, 36), each one is a possible note

    #Training
    def train(self, X, y, epochs=5000, batch_size=64):
        num_samples = X.shape[0]
        y_oh = np.eye(36)[y] #One-hot encoding
        for epoch in range(epochs): #Epoch loop. We're viewing all the data 5000 times
            idx = np.random.permutation(num_samples) #reduces overfitting
            X_s, y_s = X[idx], y_oh[idx]
            for i in range(0, num_samples, batch_size): #Learning with 64-beat tracks cause its fast and stable
                xb, yb = X_s[i:i+batch_size], y_s[i:i+batch_size]
                out = self.forward(xb)
                #Backpropogation
                dz3 = (out - yb) / batch_size #This is directly the derivative result
                dW3, db3 = np.dot(self.a2.T, dz3), np.sum(dz3, axis=0, keepdims=True) #Gradient of W and B
                dz2 = np.dot(dz3, self.W3.T) * self.relu_deriv(self.a2) #Chain rule, Layer 2
                dW2, db2 = np.dot(self.a1.T, dz2), np.sum(dz2, axis=0, keepdims=True)
                dz1 = np.dot(dz2, self.W2.T) * self.relu_deriv(self.a1) #Chain rule, Layer 2
                dW1, db1 = np.dot(xb.T, dz1), np.sum(dz1, axis=0, keepdims=True)
                for p, g in zip([self.W1, self.b1, self.W2, self.b2, self.W3, self.b3], [dW1, db1, dW2, db2, dW3, db3]):
                    p -= self.lr * g #Weight Update (g = direction of error, lr = step size)
            if epoch % 500 == 0:
                #Loss calculation
                loss = -np.mean(np.sum(y_oh * np.log(self.forward(X) + 1e-8), axis=1)) #Cross-Entropy, 1e-8: prevents log(0) error
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

if __name__ == "__main__":
    d = np.load('piano_garageband_data.npz')
    #Normalization
    X_train = (d['X'] - d['X_mean']) / d['X_std'] #Training and testing should be on the same scale.
    
    #Model creation
    model = PianoMLP(25, 512, 256, 36)
    #Training
    model.train(X_train, d['y'])
    
    #Save
    np.savez('trained_weights_garageband.npz', W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2, W3=model.W3, b3=model.b3, X_mean=d['X_mean'], X_std=d['X_std'])
    print("Model successfully trained.")