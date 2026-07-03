import torch
import torch.nn as nn
from .attention_blocks import GenomicSelfAttention

class HybridNucleicTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_heads=4, hidden_dim=128):
        super(HybridNucleicTransformer, self).__init__()
        
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim)
        
        self.local_motif_extractor = nn.Conv1d(
            in_channels=embed_dim, 
            out_channels=embed_dim, 
            kernel_size=3, 
            padding=1
        )
        self.activation = nn.GELU()
        
        self.global_attention = GenomicSelfAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, input_ids, bio_metrics_context):
        x = self.embedding(input_ids)
        
        x = x.transpose(1, 2)
        x = self.local_motif_extractor(x)
        x = self.activation(x)
        
        x = x.transpose(1, 2)
        x = self.global_attention(x)
        
        x = x.transpose(1, 2)
        x = self.global_pool(x).squeeze(-1)
        
        x_fused = torch.cat([x, bio_metrics_context], dim=1)
        return self.classifier(x_fused)
