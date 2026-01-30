import os
import json
import random

from config import ROOT, INDEX_JSONL, SPLIT_JSON, SEED

DEFAULT_VAL_RATIO = 0.10


def build_index(root: str, out_jsonl: str) -> int:
    n = 0
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)

    with open(out_jsonl, "w", encoding="utf-8") as w:
        for league in sorted(os.listdir(root)):
            l_path = os.path.join(root, league)
            if not os.path.isdir(l_path):
                continue

            for season in sorted(os.listdir(l_path)):
                s_path = os.path.join(l_path, season)
                if not os.path.isdir(s_path):
                    continue

                for match in sorted(os.listdir(s_path)):
                    mp = os.path.join(s_path, match)
                    if not os.path.isdir(mp):
                        continue

                    e1 = os.path.join(mp, "1_baidu_soccer_embeddings.npy")
                    e2 = os.path.join(mp, "2_baidu_soccer_embeddings.npy")
                    lab = os.path.join(mp, "Labels-caption.json")

                    
                    if not (os.path.exists(e1) and os.path.exists(lab)):
                        continue

                    
                    if not os.path.exists(e2):
                        e2 = e1

                    try:
                        with open(lab, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        anns = data.get("annotations", [])
                    except Exception as ex:
                        print(f"[WARN] failed to read {lab}: {ex}")
                        continue

                    for a in anns:
                        txt = (a.get("description") or "").strip()
                        pos = a.get("position", None)

                        if not txt or pos is None:
                            continue

                        
                        try:
                            pos_i = int(pos)
                        except Exception:
                            continue

                        rec = {
                            "match_id": f"{league}/{season}/{match}",
                            "emb1": e1,
                            "emb2": e2,
                            "pos": pos_i,
                            "text": txt,
                        }
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n += 1

    return n


def make_match_split(index_jsonl: str, out_split_json: str, val_ratio: float = DEFAULT_VAL_RATIO, seed: int = 42):
    matches = set()
    with open(index_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                matches.add(json.loads(line)["match_id"])
            except Exception:
                continue

    matches = sorted(matches)
    rnd = random.Random(seed)
    rnd.shuffle(matches)

    n_val = int(len(matches) * val_ratio)
    val_matches = sorted(matches[:n_val])

    split = {"val_matches": val_matches, "seed": seed, "val_ratio": val_ratio}
    os.makedirs(os.path.dirname(out_split_json), exist_ok=True)
    with open(out_split_json, "w", encoding="utf-8") as w:
        json.dump(split, w, ensure_ascii=False, indent=2)

    return split


def main(val_ratio: float = DEFAULT_VAL_RATIO, force: bool = False):
    if force and os.path.exists(INDEX_JSONL):
        os.remove(INDEX_JSONL)
    if force and os.path.exists(SPLIT_JSON):
        os.remove(SPLIT_JSON)

    if not os.path.exists(INDEX_JSONL):
        n = build_index(ROOT, INDEX_JSONL)
        print(f"Index built: {n} samples -> {INDEX_JSONL}")
    else:
        print(f"Index already exists: {INDEX_JSONL}")

    if not os.path.exists(SPLIT_JSON):
        split = make_match_split(INDEX_JSONL, SPLIT_JSON, val_ratio=val_ratio, seed=SEED)
        print(f"Split saved -> {SPLIT_JSON}  (val matches: {len(split['val_matches'])})")
    else:
        print(f"Split already exists: {SPLIT_JSON}")


if __name__ == "__main__":
    main()
