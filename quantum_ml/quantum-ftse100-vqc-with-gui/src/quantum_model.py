import pennylane as qml
from pennylane import numpy as np

class VQC:
    def __init__(self, n_qubits=6, n_layers=2, seed=42):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        np.random.seed(seed)
        self.dev = qml.device('default.qubit', wires=n_qubits, shots=None)
        # initialize trainable weights
        self.weights = 0.01 * np.random.randn(n_layers, n_qubits, 3, requires_grad=True)
        self.readout_w = np.random.randn(n_qubits, requires_grad=True) * 0.01
        self.bias = np.array(0.0, requires_grad=True)

        @qml.qnode(self.dev, interface='autograd')
        def circuit(features, weights):
            # Angle embedding
            for i in range(self.n_qubits):
                qml.RX(features[i], wires=i)
            # Variational layers
            for l in range(self.n_layers):
                for i in range(self.n_qubits):
                    rx, ry, rz = weights[l, i]
                    qml.RX(rx, wires=i)
                    qml.RY(ry, wires=i)
                    qml.RZ(rz, wires=i)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i+1])
                qml.CNOT(wires=[self.n_qubits-1, 0])
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
        self.circuit = circuit

    def forward(self, X):
        # X shape: [batch, n_qubits]
        outs = [self.circuit(x, self.weights) for x in X]
        outs = np.stack(outs)  # [batch, n_qubits]
        logits = outs @ self.readout_w + self.bias  # linear readout
        return logits

    @staticmethod
    def bce_with_logits(logits, targets):
        # stable BCE with logits
        return np.mean(np.logaddexp(0, logits) - targets * logits)

    def predict_proba(self, X):
        logits = self.forward(X)
        return 1 / (1 + np.exp(-logits))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=20, lr=0.02, batch_size=64):
        opt = qml.GradientDescentOptimizer(stepsize=lr)
        history = []
        n = len(X_train)

        def loss(weights, readout_w, bias, xb, yb):
            # tie parameters to the object during optimization
            self.weights = weights
            self.readout_w = readout_w
            self.bias = bias
            logits = self.forward(xb)
            return self.bce_with_logits(logits, yb)

        params = [self.weights, self.readout_w, self.bias]
        for ep in range(1, epochs+1):
            # mini-batch
            perm = np.random.permutation(n)
            for i in range(0, n, batch_size):
                idx = perm[i:i+batch_size]
                xb = X_train[idx]
                yb = y_train[idx]
                params = opt.step(lambda *p: loss(*p, xb, yb), params)
            self.weights, self.readout_w, self.bias = params
            # track
            train_prob = self.predict_proba(X_train)
            train_pred = (train_prob >= 0.5).astype(int)
            train_acc = float(np.mean(train_pred == y_train))
            val_acc = None
            if X_val is not None and len(X_val) > 0:
                val_prob = self.predict_proba(X_val)
                val_pred = (val_prob >= 0.5).astype(int)
                val_acc = float(np.mean(val_pred == y_val))
            history.append({'epoch': ep, 'train_acc': train_acc, 'val_acc': val_acc})
            print(f'Epoch {ep}: train_acc={train_acc:.3f}' + (f', val_acc={val_acc:.3f}' if val_acc is not None else ''))
        return history
