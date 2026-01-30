import torch
import torch.nn.functional as F
from collections import Counter
from torch.utils.data import DataLoader

from config import INDEX_JSONL, SPLIT_JSON, DEVICE, EVENT_BEST_CKPT, BATCH_SIZE,EVENT_LAST_CKPT
from soccer_dataset_event import SoccerEventDataset
from model_event import VideoEventClassifier
from events import EVENT_NAMES

def collate_fn(batch):
    return {
        "emb": torch.stack([b["emb"] for b in batch], 0),
        "event_id": torch.stack([b["event_id"] for b in batch], 0),
    }

@torch.no_grad()
def main(n_batches=30):
    ds = SoccerEventDataset(INDEX_JSONL, SPLIT_JSON, split="val")
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    emb_dim = ds[0]["emb"].shape[1]
    model = VideoEventClassifier(emb_dim).to(DEVICE)
    ckpt = torch.load(EVENT_LAST_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_c = Counter()
    ref_c = Counter()

    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        emb = b["emb"].to(DEVICE)
        y = b["event_id"].cpu().tolist()
        logits = model(emb)
        pred = logits.argmax(dim=-1).cpu().tolist()

        for yy in y:
            ref_c[EVENT_NAMES[yy]] += 1
        for pp in pred:
            pred_c[EVENT_NAMES[pp]] += 1

    print("REF top:", ref_c.most_common(10))
    print("PRED top:", pred_c.most_common(10))

if __name__ == "__main__":
    main()
