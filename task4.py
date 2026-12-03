import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

digits = load_digits()
X = digits.data
y = digits.target

print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", len(digits.target_names))

fig, ax = plt.subplots(1, 5, figsize=(10, 2.5))
for i in range(5):
    ax[i].imshow(digits.images[i], cmap="gray")
    ax[i].set_title(f"Label: {y[i]}")
    ax[i].axis("off")
plt.tight_layout()
plt.show()

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_tr_s = sc.fit_transform(X_tr)
X_te_s = sc.transform(X_te)

archs = [(10,), (64,), (128, 64), (256, 128, 64)]
mdl_128_64 = None

print("\nArchitecture      Accuracy   Params    Time(s)")
print("-------------------------------------------------")
for arch in archs:
    t0 = time.time()
    mlp = MLPClassifier(hidden_layer_sizes=arch, max_iter=500, random_state=42)
    mlp.fit(X_tr_s, y_tr)
    dt = time.time() - t0
    acc = mlp.score(X_te_s, y_te)
    params = sum(w.size + b.size for w, b in zip(mlp.coefs_, mlp.intercepts_))
    print(f"{str(arch):17s} {acc:.4f}     {params:<9d} {dt:.4f}")
    if arch == (128, 64):
        mdl_128_64 = mlp

print("\nShapes for (128, 64) model:")
for i, (w, b) in enumerate(zip(mdl_128_64.coefs_, mdl_128_64.intercepts_)):
    print(f"Layer {i+1} -> W: {w.shape}, b: {b.shape}")
print("Data flow for 1 sample: 64 -> 128 -> 64 -> 10")

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

A = X_te_s[:5]
W_list = mdl_128_64.coefs_
b_list = mdl_128_64.intercepts_

for i in range(len(W_list) - 1):
    A = relu(A @ W_list[i] + b_list[i])
manual_probs = softmax(A @ W_list[-1] + b_list[-1])

sk_probs = mdl_128_64.predict_proba(X_te_s[:5])
print("\nManual predict_proba matches sklearn:", np.allclose(manual_probs, sk_probs))