import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_or = np.array([0, 1, 1, 1])
y_nand = np.array([1, 1, 1, 0])
y_xor = np.array([0, 1, 1, 0])

def step(z):
    return 1 if z >= 0 else 0

def train_perc(X, y, lr=0.1, epochs=20):
    w = np.zeros(2)
    b = 0.0
    for _ in range(epochs):
        for xi, t in zip(X, y):
            err = t - step(np.dot(w, xi) + b)
            w += lr * err * xi
            b += lr * err
    return w, b

for name, y in [("OR", y_or), ("NAND", y_nand), ("XOR", y_xor)]:
    w, b = train_perc(X, y)
    preds = [step(np.dot(w, xi) + b) for xi in X]
    ok = (preds == y.tolist())
    print(name, "-> Preds:", preds, "| Learned:", ok)

w_or, b_or = np.array([1.0, 1.0]), -0.5
w_nand, b_nand = np.array([-1.0, -1.0]), 1.5
w_and, b_and = np.array([1.0, 1.0]), -1.5

print("\nx1 x2 | h1(OR) h2(NAND) | XOR")
print("------------------------------")
h_pts = []
for xi in X:
    h1 = step(np.dot(w_or, xi) + b_or)
    h2 = step(np.dot(w_nand, xi) + b_nand)
    out = step(np.dot(w_and, [h1, h2]) + b_and)
    h_pts.append([h1, h2])
    print(f" {xi[0]}  {xi[1]} |   {h1}       {h2}    |  {out}")

h_pts = np.array(h_pts)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(X[y_xor == 0, 0], X[y_xor == 0, 1], c='red', s=100, label='Class 0')
ax[0].scatter(X[y_xor == 1, 0], X[y_xor == 1, 1], c='blue', s=100, label='Class 1')
ax[0].set_title("Input Space (x1, x2)")
ax[0].set_xlabel("x1")
ax[0].set_ylabel("x2")
ax[0].legend()
ax[0].grid(True)

ax[1].scatter(h_pts[y_xor == 0, 0], h_pts[y_xor == 0, 1], c='red', s=100, label='Class 0')
ax[1].scatter(h_pts[y_xor == 1, 0], h_pts[y_xor == 1, 1], c='blue', s=100, label='Class 1')
ax[1].set_title("Hidden Space (h1, h2)")
ax[1].set_xlabel("h1 (OR)")
ax[1].set_ylabel("h2 (NAND)")
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
plt.show()

for sz in [(2,), (4,)]:
    solved = 0
    for rs in range(10):
        mlp = MLPClassifier(hidden_layer_sizes=sz, activation="tanh", solver="lbfgs", max_iter=1000, random_state=rs)
        mlp.fit(X, y_xor)
        if np.array_equal(mlp.predict(X), y_xor):
            solved += 1
    print(f"Hidden size {sz} -> Solved XOR in {solved}/10 runs")