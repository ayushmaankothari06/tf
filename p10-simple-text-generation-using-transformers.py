import torch
import torch.nn as nn

model = nn.Transformer()

src = torch.rand((10, 32, 512))  # (seq_len, batch, d_model)
tgt = torch.rand((20, 32, 512))

out = model(src, tgt)

print(out.shape)