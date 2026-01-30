import os
import torch

ROOT = "/content/drive/MyDrive/HU2/new/SoccerNetData/caption-2023"

SAVE_DIR = "/content/drive/MyDrive/HU2/new/outputs"
os.makedirs(SAVE_DIR, exist_ok=True)

INDEX_JSONL = os.path.join(SAVE_DIR, "caption_index.jsonl")
SPLIT_JSON  = os.path.join(SAVE_DIR, "split_matches.json")

# Data params
WINDOW_SIZE = 16
MAX_LEN = 24
HALF_LEN = 2700000

# Training params
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EPOCHS_EVENT = 6
EPOCHS_CAPTION = 6
LR_EVENT = 3e-5
LR_CAPTION = 2e-5
SEED = 42
PREFIX_LEN = 8

# Checkpointing
CKPT_EVERY_UPDATES = 300

EVENT_LAST_CKPT = os.path.join(SAVE_DIR, "last_event.pt")
EVENT_BEST_CKPT = os.path.join(SAVE_DIR, "best_event.pt")

CAP_LAST_CKPT = os.path.join(SAVE_DIR, "last_caption.pt")
CAP_BEST_CKPT = os.path.join(SAVE_DIR, "best_caption.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
