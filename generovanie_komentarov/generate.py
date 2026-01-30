
import os
import re
import json
import numpy as np
import torch
import torch.nn.functional as F
from collections import OrderedDict
from transformers import GPT2Tokenizer

from config import (
    INDEX_JSONL, SPLIT_JSON, DEVICE,
    EVENT_BEST_CKPT, EVENT_LAST_CKPT,
    CAP_BEST_CKPT, CAP_LAST_CKPT,
    PREFIX_LEN, WINDOW_SIZE, HALF_LEN
)
from events import EVENT_NAMES, EVENT_TOKENS, event_token, detect_event
from model_event import VideoEventClassifier
from model_caption import VideoPrefixGPT2
from text_clean import is_summary_text, remove_entities


def _pick_ckpt(best_path: str, last_path: str) -> str:
    return best_path if os.path.exists(best_path) else last_path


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


def load_event_ckpt_flexible(model: VideoEventClassifier, state_dict):
    sd = dict(state_dict)
    if "pos" in sd and hasattr(model, "pos"):
        ckpt_pos = sd["pos"]
        cur_pos = model.pos.data
        if ckpt_pos.shape != cur_pos.shape:
            T_old = ckpt_pos.shape[1]
            T_new = cur_pos.shape[1]
            if T_old > T_new:
                sd["pos"] = ckpt_pos[:, :T_new, :].contiguous()
            else:
                pad = ckpt_pos[:, -1:, :].repeat(1, T_new - T_old, 1)
                sd["pos"] = torch.cat([ckpt_pos, pad], dim=1).contiguous()
    model.load_state_dict(sd, strict=False)


def first_sentence(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)

    m = re.search(r"[.!?]", t)
    if m:
        return t[: m.end()].strip()

    words = t.split()
    out = " ".join(words[:28]).strip()
    if out and out[-1] not in ".!?":
        out += "."
    return out


def cleanup_generated_one_sentence(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)

    # delete "but." / "and." / "by."
    s = re.sub(r"\b(but|and|by|with)\s*\.$", ".", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(but|and|by|with)\s*$", "", s, flags=re.IGNORECASE).strip()

    if s and s[-1] not in ".!?":
        s += "."
    return s


def load_val_records(index_jsonl: str, split_json: str):
    with open(split_json, "r", encoding="utf-8") as f:
        split = json.load(f)
    val_matches = set(split.get("val_matches", []))

    records = []
    with open(index_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["match_id"] in val_matches:
                records.append(r)
    return records


def slice_window(cache: MemmapCache, r: dict):
    emb_path = r["emb1"] if r["pos"] < HALF_LEN else r["emb2"]
    full_emb = cache.get(emb_path)

    T = full_emb.shape[0]
    pos_in_half = r["pos"] if r["pos"] < HALF_LEN else (r["pos"] - HALF_LEN)
    center = int(round(pos_in_half / HALF_LEN * (T - 1)))

    start = max(0, min(center - WINDOW_SIZE // 2, T - WINDOW_SIZE))
    emb = np.array(full_emb[start:start + WINDOW_SIZE], dtype=np.float32)
    return torch.from_numpy(emb) 


def iter_valid_records(records, start_idx=0):
    for i in range(start_idx, len(records)):
        txt = (records[i].get("text", "") or "").strip()
        ev = detect_event(txt)
        if (not is_summary_text(txt)) and (ev != "other"):
            yield i, records[i]


@torch.no_grad()
def main(
    start_idx: int = 0,
    n: int = 10,
    ev_conf_th: float = 0.20,
    max_new_tokens: int = 24,   
    min_new_tokens: int = 10
):
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    tok.add_special_tokens({"additional_special_tokens": EVENT_TOKENS})

    records = load_val_records(INDEX_JSONL, SPLIT_JSON)
    if len(records) == 0:
        raise RuntimeError("VAL records empty. Check SPLIT_JSON / INDEX_JSONL paths.")

    cache = MemmapCache(max_open=6)


    first_i, first_r = next(iter_valid_records(records, start_idx=start_idx), (None, None))
    if first_r is None:
        raise RuntimeError("No valid (non-summary, non-other) records found in VAL.")
    emb0 = slice_window(cache, first_r).unsqueeze(0)
    emb_dim = emb0.shape[-1]

    ev_model = VideoEventClassifier(emb_dim).to(DEVICE)
    ev_path = _pick_ckpt(EVENT_BEST_CKPT, EVENT_LAST_CKPT)
    ev_ckpt = torch.load(ev_path, map_location=DEVICE)
    load_event_ckpt_flexible(ev_model, ev_ckpt["model"])
    ev_model.eval()

    cap_model = VideoPrefixGPT2("gpt2", emb_dim=emb_dim, prefix_len=PREFIX_LEN).to(DEVICE)
    cap_model.gpt2.resize_token_embeddings(len(tok))
    cap_path = _pick_ckpt(CAP_BEST_CKPT, CAP_LAST_CKPT)
    cap_ckpt = torch.load(cap_path, map_location=DEVICE)
    cap_model.load_state_dict(cap_ckpt["model"], strict=True)
    cap_model.eval()

    print("Event ckpt:", ev_path)
    print("Caption ckpt:", cap_path)
    print("-" * 80)

    k = 0
    for idx, r in iter_valid_records(records, start_idx=start_idx):
        emb = slice_window(cache, r).unsqueeze(0).to(DEVICE)

        raw = (r.get("text", "") or "").strip()
        gt_ev = detect_event(raw)
        clean = remove_entities(raw)

        # event pred
        probs = F.softmax(ev_model(emb), dim=-1).squeeze(0)
        other_id = EVENT_NAMES.index("other")
        probs2 = probs.clone()
        probs2[other_id] = 0.0

        conf, pred_id = probs2.max(dim=0)
        conf = float(conf.item())
        pred_id = int(pred_id.item())

        if conf >= ev_conf_th:
            pred_name = EVENT_NAMES[pred_id]
            pred_tok = event_token(pred_name)
        else:
            pred_name = "low_conf"
            pred_tok = None

  
        prefix = cap_model.make_prefix(emb)

        if pred_tok is not None:
            prompt_ids = tok(pred_tok, return_tensors="pt").input_ids.to(DEVICE)
            tok_emb = cap_model.gpt2.transformer.wte(prompt_ids)
            inputs_embeds = torch.cat([prefix, tok_emb], dim=1)
        else:
            inputs_embeds = prefix

        attn = torch.ones((1, inputs_embeds.shape[1]), device=DEVICE, dtype=torch.long)

        out_ids = cap_model.gpt2.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.8,
            repetition_penalty=1.2,
            no_repeat_ngram_size=4,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )

        gen_full = tok.decode(out_ids[0], skip_special_tokens=False)
        gen_1 = cleanup_generated_one_sentence(first_sentence(gen_full))

        print(f"IDX: {idx}")
        print("match_id:", r.get("match_id"))
        print("pos:", r.get("pos"))
        print(f"GT event: {gt_ev} | Pred event: {pred_name} (conf={conf:.3f}, th={ev_conf_th})")
        print("\nGT RAW:", first_sentence(raw))
        print("GT CLEAN:", first_sentence(f"{event_token(gt_ev)} {clean}".strip()))
        print("GEN:", gen_1)
        print("-" * 80)

        k += 1
        if k >= n:
            break


if __name__ == "__main__":
    main(start_idx=0, n=10, ev_conf_th=0.20, max_new_tokens=24, min_new_tokens=10)
