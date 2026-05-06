import torch
import torch.nn as nn
import math

# ---- Hyperparameters ----
vocab_size = 10000
d_model = 256
nhead = 8
num_layers = 4
seq_len = 10
batch_size = 2

# ---- Embedding + Positional Encoding ----
embedding = nn.Embedding(vocab_size, d_model)

def positional_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # (seq_len, d_model)

# ---- Mask (causal / future masking) ----
def generate_mask(sz):
    mask = torch.triu(torch.ones(sz, sz))
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask

# ---- Transformer Decoder ----
decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead)
transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

# ---- Output Layer ----
fc_out = nn.Linear(d_model, vocab_size)

# ---- Forward Pass Function ----
def forward(x):
    # x: (batch, seq_len)
    emb = embedding(x) * math.sqrt(d_model)  # (batch, seq_len, d_model)
    pe = positional_encoding(seq_len, d_model).to(x.device)
    emb = emb + pe.unsqueeze(0)

    emb = emb.permute(1, 0, 2)  # (seq_len, batch, d_model)

    mask = generate_mask(seq_len).to(x.device)

    # decoder-only trick (tgt = memory)
    out = transformer_decoder(emb, emb, tgt_mask=mask)

    out = out.permute(1, 0, 2)  # (batch, seq_len, d_model)

    return fc_out(out)

# ---- Example Run ----
x = torch.randint(0, vocab_size, (batch_size, seq_len))
y = forward(x)

print(y.shape)  # (batch_size, seq_len, vocab_size)