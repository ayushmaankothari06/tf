import torch

# sample input (batch_size, seq_len, d_model)
x = torch.randn(2, 3, 4)

eps = 1e-6

# Step 1: compute mean
mean = x.mean(dim=-1, keepdim=True)

# Step 2: compute variance
var = x.var(dim=-1, keepdim=True, unbiased=False)

# Step 3: normalize
x_norm = (x - mean) / torch.sqrt(var + eps)

# Step 4: scale and shift (learnable params)
gamma = torch.ones(x.size(-1))
beta = torch.zeros(x.size(-1))

output = gamma * x_norm + beta

print(output)