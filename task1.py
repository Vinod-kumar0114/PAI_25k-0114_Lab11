import numpy as np
import matplotlib.pyplot as plt

x = np.array([0.6, -0.3, 0.8, 0.1])
w = np.array([0.5, 0.9, -0.4, 0.7])
b = -0.2

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def tanh(z):
    return np.tanh(z)

def relu(z):
    return np.maximum(0, z)

def neuron(x, w, b, activation):
    z = np.dot(w, x) + b
    if activation == "sigmoid": return z, sigmoid(z)
    elif activation == "tanh": return z, tanh(z)
    elif activation == "relu": return z, relu(z)

for act in ["sigmoid", "tanh", "relu"]:
    z, out = neuron(x, w, b, act)
    print(act, "-> z:", round(z, 4), "| output:", round(out, 4))

def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)

def d_tanh(z):
    return 1 - np.tanh(z) ** 2

def d_relu(z):
    return np.where(z > 0, 1.0, 0.0)

z_vals = np.linspace(-6, 6, 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].plot(z_vals, sigmoid(z_vals), label="Sigmoid")
ax[0].plot(z_vals, tanh(z_vals), label="Tanh")
ax[0].plot(z_vals, relu(z_vals), label="ReLU")
ax[0].set_title("Activation Functions")
ax[0].set_xlabel("z")
ax[0].set_ylabel("f(z)")
ax[0].legend()
ax[0].grid(True)

ax[1].plot(z_vals, d_sigmoid(z_vals), label="Sigmoid'")
ax[1].plot(z_vals, d_tanh(z_vals), label="Tanh'")
ax[1].plot(z_vals, d_relu(z_vals), label="ReLU'")
ax[1].set_title("Derivatives")
ax[1].set_xlabel("z")
ax[1].set_ylabel("f'(z)")
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
plt.show()

def softmax(scores):
    e = np.exp(scores - np.max(scores))
    return e / np.sum(e)

sc = np.array([3.0, 1.0, 0.2, -1.0])
p1 = softmax(sc)
p2 = softmax(sc + 100)

print("\nSoftmax probs:", np.round(p1, 4), "| Sum:", round(np.sum(p1), 4))
print("Shifted probs:", np.round(p2, 4), "| Same:", np.allclose(p1, p2))