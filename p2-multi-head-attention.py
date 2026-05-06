import numpy as np

# Input sequence (3 tokens, embedding dimension = 4)
X = np.array([
    [1, 0, 1, 0],
    [0, 2, 0, 2],
    [1, 1, 1, 1]
])

# Parameters
d_model = 4
num_heads = 2
d_k = d_model // num_heads

# Weight matrices
WQ = np.random.rand(d_model, d_model)
WK = np.random.rand(d_model, d_model)
WV = np.random.rand(d_model, d_model)
WO = np.random.rand(d_model, d_model)

# Step 1: Linear projections
Q = np.dot(X, WQ)
K = np.dot(X, WK)
V = np.dot(X, WV)

# Step 2: Split into multiple heads
def split_heads(X, num_heads):
    return X.reshape(X.shape[0], num_heads, d_k)

Q_heads = split_heads(Q, num_heads)
K_heads = split_heads(K, num_heads)
V_heads = split_heads(V, num_heads)

# Softmax function
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum(axis=-1, keepdims=True)

heads_output = []

# Step 3: Attention for each head
for i in range(num_heads):
    Qh = Q_heads[:, i, :]
    Kh = K_heads[:, i, :]
    Vh = V_heads[:, i, :]

    scores = np.dot(Qh, Kh.T)
    scaled_scores = scores / np.sqrt(d_k)
    attention_weights = softmax(scaled_scores)

    head_output = np.dot(attention_weights, Vh)
    heads_output.append(head_output)

# Step 4: Concatenate heads
concat_heads = np.concatenate(heads_output, axis=1)

# Step 5: Final linear projection
output = np.dot(concat_heads, WO)

print("Multi Head Attention Output:\n", output)