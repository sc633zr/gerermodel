import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from collections import defaultdict

from config import INDEX_JSONL, SPLIT_JSON, DEVICE, EVENT_BEST_CKPT, EVENT_LAST_CKPT, BATCH_SIZE
from soccer_dataset_event import SoccerEventDataset
from model_event import VideoEventClassifier
from events import EVENT_NAMES

def collate_fn(batch):
    return {
        "emb": torch.stack([b["emb"] for b in batch], 0),
        "event_id": torch.stack([b["event_id"] for b in batch], 0),
    }

def _pick_ckpt(best_path: str, last_path: str) -> str:
    return best_path if os.path.exists(best_path) else last_path

@torch.no_grad()
def run_eval(ckpt_path: str, split="val", save_json_path=None):
    ds = SoccerEventDataset(INDEX_JSONL, SPLIT_JSON, split=split)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)

    emb_dim = ds[0]["emb"].shape[1]
    model = VideoEventClassifier(emb_dim).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    y_true = []
    y_pred = []

    for b in loader:
        emb = b["emb"].to(DEVICE)
        y = b["event_id"].cpu().numpy().tolist()

        logits = model(emb)
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()

        y_true.extend(y)
        y_pred.extend(pred)

    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)

    C = len(EVENT_NAMES)
    cm = np.zeros((C, C), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    acc = float((y_true == y_pred).mean())

    # per-class precision/recall/f1
    eps = 1e-12
    prec = np.zeros(C, dtype=np.float64)
    rec  = np.zeros(C, dtype=np.float64)
    f1   = np.zeros(C, dtype=np.float64)
    support = cm.sum(axis=1)

    for k in range(C):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        prec[k] = tp / (tp + fp + eps)
        rec[k]  = tp / (tp + fn + eps)
        f1[k]   = 2 * prec[k] * rec[k] / (prec[k] + rec[k] + eps)

    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * (support / (support.sum() + eps))).sum())

    out = {
        "split": split,
        "ckpt": ckpt_path,
        "N": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            EVENT_NAMES[i]: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            } for i in range(C)
        },
        "confusion_matrix": cm.tolist(),
    }

    # extra: metrics without "other"
    other_id = EVENT_NAMES.index("other")
    mask = (y_true != other_id)
    if mask.any():
        yt = y_true[mask]
        yp = y_pred[mask]
        acc_no_other = float((yt == yp).mean())

        # macro-f1 over non-other classes only
        keep = [i for i in range(C) if i != other_id]
        macro_no_other = float(f1[keep].mean())
        out["no_other"] = {
            "N": int(mask.sum()),
            "accuracy": acc_no_other,
            "macro_f1": macro_no_other,
        }

    if save_json_path:
        os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    return out

def main():
    ckpt_path = _pick_ckpt(EVENT_BEST_CKPT, EVENT_LAST_CKPT)
    res = run_eval(ckpt_path, split="val", save_json_path=os.path.join(os.path.dirname(ckpt_path), "event_metrics.json"))

    print("=== EVENT EVAL ===")
    print("ckpt:", res["ckpt"])
    print("N:", res["N"])
    print("accuracy:", f'{res["accuracy"]:.3f}')
    print("macro_f1:", f'{res["macro_f1"]:.3f}')
    print("weighted_f1:", f'{res["weighted_f1"]:.3f}')
    if "no_other" in res:
        print("no_other N:", res["no_other"]["N"])
        print("no_other accuracy:", f'{res["no_other"]["accuracy"]:.3f}')
        print("no_other macro_f1:", f'{res["no_other"]["macro_f1"]:.3f}')
    print("Saved: event_metrics.json")

if __name__ == "__main__":
    main()
