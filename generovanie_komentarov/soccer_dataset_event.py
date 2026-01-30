import json
import numpy as np
import torch
from torch.utils.data import Dataset
from collections import OrderedDict

from config import WINDOW_SIZE, HALF_LEN
from events import detect_event, EVENT2ID
from text_clean import is_summary_text

class MemmapCache:
    def __init__(self, max_open=6):
        self.max_open = max_open
        self.cache = OrderedDict()

    def get(self, path: str):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        arr = np.load(path, mmap_mode="r")
        self.cache[path] = arr
        if len(self.cache) > self.max_open:
            self.cache.popitem(last=False)
        return arr

class SoccerEventDataset(Dataset):
    def __init__(self, index_jsonl: str, split_json: str, split="train"):
        self.cache = MemmapCache(max_open=6)

        with open(split_json, "r", encoding="utf-8") as f:
            split_data = json.load(f)
        val_matches = set(split_data.get("val_matches", []))

        records = []
        with open(index_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                is_val = r["match_id"] in val_matches
                if (split == "val" and is_val) or (split == "train" and not is_val):
                    records.append(r)

       
        if split == "train":
            filtered = []
            for r in records:
                txt = r.get("text", "") or ""
                if is_summary_text(txt):
                    continue
                
                filtered.append(r)
            self.records = filtered
        else:
            self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]

        emb_path = r["emb1"] if r["pos"] < HALF_LEN else r["emb2"]
        full_emb = self.cache.get(emb_path)

        T = full_emb.shape[0]
        pos_in_half = r["pos"] if r["pos"] < HALF_LEN else (r["pos"] - HALF_LEN)
        center = int(round(pos_in_half / HALF_LEN * (T - 1)))

        start = max(0, min(center - WINDOW_SIZE // 2, T - WINDOW_SIZE))
        emb = np.array(full_emb[start:start + WINDOW_SIZE], dtype=np.float32)

        ev = detect_event(r.get("text", ""))
        y = EVENT2ID.get(ev, EVENT2ID["other"])  

        return {
            "emb": torch.from_numpy(emb),
            "event_id": torch.tensor(y, dtype=torch.long),
        }
