import torch
from torch import nn
from config import WINDOW_SIZE
from events import EVENT_NAMES

class VideoEventClassifier(nn.Module):
    def __init__(self, emb_dim: int, hidden: int = 384, dropout: float = 0.2):
        super().__init__()
        self.in_norm = nn.LayerNorm(emb_dim)

        self.projector = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pos = nn.Parameter(torch.randn(1, WINDOW_SIZE, hidden))

        self.attn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1)
        )

        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(EVENT_NAMES))  
        )

    def forward(self, emb: torch.Tensor):
        emb = self.in_norm(emb)
        x = self.projector(emb) + self.pos         

        a = self.attn(x).squeeze(-1)               
        w = torch.softmax(a, dim=1).unsqueeze(-1)  
        pooled = (x * w).sum(dim=1)                

        return self.head(pooled)                    
