import numpy as np

layer_sizes = [3, 4, 3, 2]
np.random.seed(7)
X = np.random.rand(6, 3)

def init_params(sizes, seed):
    np.random.seed(seed)
    params = {}
    tot = 0
    for i in range(1, len(sizes)):
        W = np.random.randn(sizes[i-1], sizes[i]) * 0.5
        b = np.zeros(sizes[i])
        params[f"W{i}"] = W
        params[f"b{i}"] = b
        p_cnt = sizes[i-1] * sizes[i] + sizes[i]
        tot += p_cnt
        print(f"Layer {i} -> W{i}: {W.shape}, b{i}: {b.shape}, params: {p_cnt}")
    print("Total parameters:", tot)
    return params

def relu(Z):
    return np.maximum(0, Z)

def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))

def softmax(Z):
    e = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def forward(X, params, act="relu"):
    cache = {"A0": X}
    A = X
    L = len(params) // 2
    print("\nInput shape:", A.shape)

    for i in range(1, L):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = relu(Z) if act == "relu" else sigmoid(Z)
        cache[f"Z{i}"] = Z
        cache[f"A{i}"] = A
        print(f"Hidden {i} shape:", A.shape)

    ZL = A @ params[f"W{L}"] + params[f"b{L}"]
    AL = softmax(ZL)
    cache[f"Z{L}"] = ZL
    cache[f"A{L}"] = AL
    print("Output shape:", AL.shape)
    return AL, cache

params = init_params(layer_sizes, 7)

probs_r, cache_r = forward(X, params, "relu")
print("ReLU Probs:\n", np.round(probs_r, 3))
print("Predicted classes:", np.argmax(probs_r, axis=1))
print("Row sums:", np.round(np.sum(probs_r, axis=1), 3))

probs_s, cache_s = forward(X, params, "sigmoid")
z_relu = np.sum(cache_r["A1"] == 0) + np.sum(cache_r["A2"] == 0)
z_sig = np.sum(cache_s["A1"] == 0) + np.sum(cache_s["A2"] == 0)

print("\nExact zeros in ReLU hidden layers:", z_relu)
print("Exact zeros in Sigmoid hidden layers:", z_sig)