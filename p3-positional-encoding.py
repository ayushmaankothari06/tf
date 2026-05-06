import torch
import math
import torch.nn as nn

# Step 1: Input sentence
sentence = ["I", "love", "AI"]

# Vocabulary mapping
vocab = {"I": 0, "love": 1, "AI": 2}
indices = [vocab[word] for word in sentence]

# Convert to tensor
input_tensor = torch.tensor(indices).unsqueeze(0)   # shape: (1, seq_len)

# Step 2: Embedding
d_model = 8
embedding = nn.Embedding(num_embeddings=10, embedding_dim=d_model)
embedded = embedding(input_tensor)

print("Word Embeddings:\n", embedded)

# Step 3: Positional Encoding
seq_len = input_tensor.size(1)

# Create positional encoding matrix
pe = torch.zeros(seq_len, d_model)
position = torch.arange(0, seq_len).unsqueeze(1)

div_term = torch.exp(
    torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
)

pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)

# Add batch dimension
pe = pe.unsqueeze(0)  # (1, seq_len, d_model)

print("\nPositional Encoding:\n", pe)

# Step 4: Add PE to embeddings
output = embedded + pe

print("\nFinal Output (Embedding + PE):\n", output)