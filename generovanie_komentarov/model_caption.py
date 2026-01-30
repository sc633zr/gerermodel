
import torch
from torch import nn
from transformers import GPT2LMHeadModel


class VideoPrefixGPT2(nn.Module):


    def __init__(
        self,
        gpt2_name: str,
        emb_dim: int,
        prefix_len: int = 8,
        hidden: int = 512,
        dropout: float = 0.15,
        prefix_dropout: float = 0.10,
    ):
        super().__init__()
        self.prefix_len = prefix_len

        self.gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_name)
        gpt_dim = self.gpt2.config.n_embd  # 768

        
        self.video_norm = nn.LayerNorm(emb_dim)

        self.frame_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.GELU(),            
            nn.Dropout(dropout),
        )

     
        self.attn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1)
        )

  
        self.to_prefix = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),              
            nn.Dropout(dropout),
            nn.Linear(hidden, prefix_len * gpt_dim),
        )

        self.prefix_drop = nn.Dropout(prefix_dropout)

    def make_prefix(self, emb: torch.Tensor) -> torch.Tensor:
       
        emb = self.video_norm(emb)         
        h = self.frame_proj(emb)           

        a = self.attn(h).squeeze(-1)       
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)        

        prefix = self.to_prefix(pooled)   
        prefix = prefix.view(emb.size(0), self.prefix_len, -1)
        prefix = self.prefix_drop(prefix)

        return prefix

    def forward(self, emb, input_ids, attention_mask, labels=None):
        B = emb.shape[0]

        prefix = self.make_prefix(emb)     
        tok_emb = self.gpt2.transformer.wte(input_ids) 

        inputs_embeds = torch.cat([prefix, tok_emb], dim=1)

        prefix_mask = torch.ones(
            (B, self.prefix_len),
            device=attention_mask.device,
            dtype=attention_mask.dtype
        )
        attn = torch.cat([prefix_mask, attention_mask], dim=1)

        if labels is not None:
            pad = torch.full(
                (B, self.prefix_len),
                -100,
                device=labels.device,
                dtype=labels.dtype
            )
            labels = torch.cat([pad, labels], dim=1)

        return self.gpt2(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            labels=labels
        )
