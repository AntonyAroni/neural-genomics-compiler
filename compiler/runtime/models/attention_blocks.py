import torch
import torch.nn as nn

class GenomicSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(GenomicSelfAttention, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        residual = x
        attn_output, _ = self.attention(x, x, x)
        out = self.layer_norm(residual + self.dropout(attn_output))
        return out
