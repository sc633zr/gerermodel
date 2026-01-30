import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from collections import OrderedDict

from config import WINDOW_SIZE, MAX_LEN, HALF_LEN
from events import detect_event, event_token
from text_clean import is_summary_text, remove_entities

class MemmapCache:
    def __init__(self, max_open=2): 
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


class SoccerCaptionDataset(Dataset):
    def __init__(self, index_jsonl: str, split_json: str, tokenizer, split="train", keep_other_ratio=0.2):
        self.tokenizer = tokenizer
        self.cache = MemmapCache(max_open=2)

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
            rnd = random.Random(42)
            filtered = []
            for r in records:
                txt = r.get("text", "") or ""
                if is_summary_text(txt):
                    continue

                ev = detect_event(txt)

               
                if ev == "other" and rnd.random() > keep_other_ratio:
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

        raw_text = (r.get("text") or "").strip()
        ev = detect_event(raw_text)
        ev_tok = event_token(ev)

        clean = remove_entities(raw_text)
        target = f"{ev_tok} {clean}".strip()

        tok = self.tokenizer(
            target,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )

        input_ids = tok["input_ids"].squeeze(0)
        attention_mask = tok["attention_mask"].squeeze(0).long()

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "emb": torch.from_numpy(emb),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "target_text": target, 
        }
