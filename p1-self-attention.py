import numpy as np

X = np.array([
    [1, 0, 1, 0],
    [0, 2, 0, 2],
    [1, 1, 1, 1]
])

Wq = np.random.rand(4, 4)
Wk = np.random.rand(4, 4)
Wv = np.random.rand(4, 4)

# Step 1: Create Query, Key, Value matrices
Q = np.dot(X, Wq)
K = np.dot(X, Wk)
V = np.dot(X, Wv)

# Step 2: Calculate Attention Scores
scores = np.dot(Q, K.T)

# Step 3: Scale scores
dk = K.shape[1]
scaled_scores = scores / np.sqrt(dk)

# Step 4: Softmax function
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum(axis=-1, keepdims=True)

attention_weights = softmax(scaled_scores)

# Step 5: Final output
output = np.dot(attention_weights, V)

print("Query Matrix:\n", Q)
print("Key Matrix:\n", K)
print("Value Matrix:\n", V)
print("Attention Weights:\n", attention_weights)
print("Self Attention Output:\n", output)
