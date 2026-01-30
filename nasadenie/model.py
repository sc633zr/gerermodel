import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

# Temporal window size for event classification model (fixed to 16 frames)
WINDOW_SIZE = 16

# List of soccer event types that the classifier can recognize
EVENT_NAMES = [
    "red_card", "yellow_card", "goal", "penalty", "substitution",
    "corner", "free_kick", "offside", "foul", "shot", "save",
    "kickoff", "half_time", "full_time", "stoppage_time", "other"
]


# Event classification model: classifies soccer events from video embeddings
class VideoEventClassifier(nn.Module):
    def __init__(self, emb_dim: int, hidden: int = 384, dropout: float = 0.2):
        super().__init__()

        # Normalize input embeddings
        self.in_norm = nn.LayerNorm(emb_dim)

        # Project embeddings from emb_dim to hidden dimension
        self.projector = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learnable positional embeddings for temporal context
        self.pos = nn.Parameter(torch.randn(1, WINDOW_SIZE, hidden))

        # Temporal attention mechanism to weight important frames
        self.attn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1)
        )

        # Classification head that outputs event probabilities
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(EVENT_NAMES))
        )

    def forward(self, emb):
        # Normalize input
        emb = self.in_norm(emb)
        # Project and add positional encoding
        x = self.projector(emb) + self.pos
        # Compute temporal attention weights
        a = self.attn(x).squeeze(-1)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        # Apply attention pooling to aggregate temporal information
        pooled = (x * w).sum(dim=1)
        # Classify the event
        return self.head(pooled)



# Caption generation model: generates commentary using prefix-tuning on GPT-2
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
        # Load pre-trained GPT-2 model
        self.gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_name)
        gpt_dim = self.gpt2.config.n_embd

        # Normalize input video embeddings
        self.video_norm = nn.LayerNorm(emb_dim)

        # Project video embeddings to hidden dimension
        self.frame_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Temporal attention pooling mechanism
        self.attn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1)
        )

        # Transform pooled representation to prefix embeddings for GPT-2
        self.to_prefix = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, prefix_len * gpt_dim),
        )

        # Dropout applied after prefix generation
        self.prefix_drop = nn.Dropout(prefix_dropout)

    def make_prefix(self, emb):
        # Normalize and project video embeddings
        emb = self.video_norm(emb)
        h = self.frame_proj(emb)

        # Compute temporal attention weights
        a = self.attn(h).squeeze(-1)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        # Pool using attention weights
        pooled = (h * w).sum(dim=1)

        # Generate prefix embeddings for GPT-2
        prefix = self.to_prefix(pooled)
        prefix = prefix.view(emb.size(0), self.prefix_len, -1)
        return self.prefix_drop(prefix)

    @torch.no_grad()
    def generate(self, emb, tokenizer, event_name: str, max_new_tokens=30):
        # Generate prefix embeddings from video embedding
        prefix = self.make_prefix(emb)

        # Create prompt with detected event name
        prompt = f"<{event_name}>"
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(emb.device)

        # Get token embeddings and concatenate with prefix
        tok_emb = self.gpt2.transformer.wte(input_ids)
        inputs_embeds = torch.cat([prefix, tok_emb], dim=1)

        # Generate commentary using GPT-2 with prefix
        return self.gpt2.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )



# End-to-end pipeline combining event classification and commentary generation
class SoccerPipeline:
    def __init__(self, event_model, caption_model, device="cpu"):
        # Load event classification model in eval mode
        self.event_model = event_model.to(device).eval()
        # Load caption generation model in eval mode
        self.caption_model = caption_model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def run(self, emb, tokenizer, event_names, max_new_tokens=30):
        # Step 1: Classify the event from video embeddings
        logits = self.event_model(emb)
        event_id = logits.argmax(dim=-1).item()
        event_name = event_names[event_id]

        # Step 2: Generate commentary for the detected event
        caption_ids = self.caption_model.generate(
            emb=emb,
            tokenizer=tokenizer,
            event_name=event_name,
            max_new_tokens=max_new_tokens
        )

        return event_name, caption_ids
