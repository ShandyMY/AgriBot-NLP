
import numpy as np
import pandas as pd

np.random.seed(42)

# Empat token sebagai contoh
tokens = ["daun", "cabai", "menguning", "bawah"]

# Dimensi embedding sederhana untuk simulasi
n = len(tokens)
d = 4

# Membuat representasi embedding
X = np.random.randn(n, d)

# Membuat matriks Query, Key, Value
Wq = np.random.randn(d, d)
Wk = np.random.randn(d, d)
Wv = np.random.randn(d, d)

Q = X @ Wq
K = X @ Wk
V = X @ Wv

# Menghitung skor attention
scores = Q @ K.T / np.sqrt(d)

# Fungsi softmax
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Menghitung attention weights
weights = softmax(scores)

# Menghitung hasil attention
output = weights @ V

print("TOKEN:")
print(tokens)

print("\nMATRIKS QUERY:")
print(Q.round(3))

print("\nMATRIKS KEY:")
print(K.round(3))

print("\nMATRIKS VALUE:")
print(V.round(3))

print("\nATTENTION WEIGHTS:")
df = pd.DataFrame(
    weights.round(3),
    index=tokens,
    columns=tokens
)
print(df)

print("\nHASIL ATTENTION:")
print(output.round(3))
