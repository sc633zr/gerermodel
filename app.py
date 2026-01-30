# Import required libraries
import os
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer

from model import VideoEventClassifier, VideoPrefixGPT2, SoccerPipeline, EVENT_NAMES

# Configuration: device, model hyperparameters, and file paths
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMB_DIM = 8576
WINDOW_SIZE = 16
PREFIX_LEN = 8

DATA_DIR = "data"
EVENT_CKPT = "event_checkpoints_v2/best_event.pt"
CAPTION_CKPT = "event_checkpoints_v2/best_caption.pt"

# Setup Streamlit page
st.set_page_config(
    page_title="Football Event Recognition & Commentary Generation",
    layout="wide"
)


# Load models and tokenizer (cached)
@st.cache_resource
def load_pipeline():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    event_model = VideoEventClassifier(EMB_DIM)
    event_model.load_state_dict(torch.load(EVENT_CKPT, map_location=DEVICE)["model"])

    caption_model = VideoPrefixGPT2("gpt2", EMB_DIM, PREFIX_LEN)
    caption_model.gpt2.resize_token_embeddings(50273)
    caption_model.load_state_dict(torch.load(CAPTION_CKPT, map_location=DEVICE)["model"])

    return SoccerPipeline(event_model, caption_model, DEVICE), tokenizer


pipeline, tokenizer = load_pipeline()

# UI: Title and controls
st.title("Football Event Recognition & Commentary Generation")
st.markdown("---")

matches = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))
selected_match = st.selectbox("Select match", matches)

start_minute = st.slider("Start minute", 0, 115, 45)
duration = st.slider("Segment duration (minutes)", 1, 10, 3)

# Process and analyze selected segment
if st.button("Analyze Segment", type="primary"):
    with st.spinner("Running pipeline..."):
        # Load embeddings from both halves
        path = os.path.join(DATA_DIR, selected_match)
        emb1 = np.load(os.path.join(path, "1_baidu_soccer_embeddings.npy"))
        emb2 = np.load(os.path.join(path, "2_baidu_soccer_embeddings.npy"))
        emb_all = np.concatenate([emb1, emb2], axis=0)

        # Extract time segment
        fps = emb_all.shape[0] // 120
        segment = emb_all[start_minute*fps:(start_minute+duration)*fps]

        # Normalize to fixed window size
        if len(segment) < WINDOW_SIZE:
            pad = np.zeros((WINDOW_SIZE - len(segment), EMB_DIM))
            segment = np.concatenate([segment, pad])
        else:
            segment = segment[:WINDOW_SIZE]

        # Run pipeline
        emb = torch.tensor(segment).float().unsqueeze(0).to(DEVICE)

        event, caption_ids = pipeline.run(emb, tokenizer, EVENT_NAMES)
        caption = tokenizer.decode(caption_ids[0], skip_special_tokens=True)

    st.success(f"Detected event: {event}")
    st.markdown(f"**{caption}**")
