import os, math, time
import torch
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer, get_linear_schedule_with_warmup

from config import (
    INDEX_JSONL, SPLIT_JSON, SAVE_DIR, DEVICE,
    BATCH_SIZE, GRAD_ACCUM_STEPS, EPOCHS_CAPTION, LR_CAPTION,
    CAP_LAST_CKPT, CAP_BEST_CKPT, PREFIX_LEN
)
from events import EVENT_TOKENS
from soccer_dataset_caption import SoccerCaptionDataset
from model_caption import VideoPrefixGPT2
from utils_ckpt import save_ckpt, load_ckpt


CKPT_EVERY_UPDATES_LOCAL = 100  


def collate_fn(batch):
    return {
        "emb": torch.stack([b["emb"] for b in batch], 0),
        "input_ids": torch.stack([b["input_ids"] for b in batch], 0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], 0),
        "labels": torch.stack([b["labels"] for b in batch], 0),
    }


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total = 0.0
    n = 0
    for b in loader:
        out = model(
            emb=b["emb"].to(DEVICE),
            input_ids=b["input_ids"].to(DEVICE),
            attention_mask=b["attention_mask"].to(DEVICE),
            labels=b["labels"].to(DEVICE),
        )
        total += float(out.loss.item())
        n += 1
    return total / max(1, n)


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

   
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    tok.add_special_tokens({"additional_special_tokens": EVENT_TOKENS})


    train_ds = SoccerCaptionDataset(INDEX_JSONL, SPLIT_JSON, tok, split="train", keep_other_ratio=0.2)
    val_ds   = SoccerCaptionDataset(INDEX_JSONL, SPLIT_JSON, tok, split="val")

   
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=False, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False, collate_fn=collate_fn
    )

 
    emb_dim = train_ds[0]["emb"].shape[1]
    model = VideoPrefixGPT2("gpt2", emb_dim=emb_dim, prefix_len=PREFIX_LEN).to(DEVICE)
    model.gpt2.resize_token_embeddings(len(tok))

    for p in model.gpt2.parameters():
        p.requires_grad = False

    # unfreeze last 2 transformer block
    N_UNFREEZE = 2
    for block in model.gpt2.transformer.h[-N_UNFREEZE:]:
        for p in block.parameters():
            p.requires_grad = True

    for p in model.gpt2.transformer.ln_f.parameters():
        p.requires_grad = True

   
    prefix_params = []
    gpt2_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("gpt2."):
            gpt2_params.append(p)
        else:
            prefix_params.append(p)

    n_trainable = sum(p.numel() for p in prefix_params + gpt2_params)
    print(f"[caption] train size={len(train_ds)} val size={len(val_ds)}")
    print(f"[caption] trainable params: {n_trainable/1e6:.2f}M  (unfreeze last {N_UNFREEZE} blocks)")

    # optimizer with 2 LRs:
    # prefix learns faster, GPT2 blocks much slower
    optimizer = torch.optim.AdamW(
        [
            {"params": prefix_params, "lr": LR_CAPTION, "weight_decay": 0.01},
            {"params": gpt2_params,   "lr": LR_CAPTION * 0.1, "weight_decay": 0.01},
        ]
    )

    updates_per_epoch = max(1, math.ceil(len(train_loader) / GRAD_ACCUM_STEPS))
    total_updates = updates_per_epoch * EPOCHS_CAPTION

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.05 * total_updates),
        num_training_steps=total_updates
    )

    use_amp = DEVICE.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    
    start_epoch, global_step, train_hist, val_hist, best_val = load_ckpt(
        CAP_LAST_CKPT, model, optimizer, scheduler, scaler, map_location=DEVICE
    )
    if not math.isfinite(float(best_val)):
        best_val = float("inf")

    print(f"[caption] resume epoch={start_epoch} step={global_step} best_val={best_val}")

    for epoch in range(start_epoch, EPOCHS_CAPTION):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running = 0.0
        accum = 0
        t0 = time.time()

        for step_i, b in enumerate(train_loader, start=1):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(
                    emb=b["emb"].to(DEVICE),
                    input_ids=b["input_ids"].to(DEVICE),
                    attention_mask=b["attention_mask"].to(DEVICE),
                    labels=b["labels"].to(DEVICE),
                )
                loss = out.loss / GRAD_ACCUM_STEPS

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running += float(loss.item()) * GRAD_ACCUM_STEPS
            accum += 1

            if accum == GRAD_ACCUM_STEPS:
                # clip
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(prefix_params + gpt2_params, 1.0)

                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                accum = 0

                if global_step % 20 == 0:
                    dt = time.time() - t0
                    print(f"[caption] step={global_step} avg_loss~{running/max(1,step_i):.4f} time={dt:.1f}s")

                if global_step % CKPT_EVERY_UPDATES_LOCAL == 0:
                    save_ckpt(CAP_LAST_CKPT, model, optimizer, scheduler, scaler,
                              epoch, global_step, train_hist, val_hist, best_val)
                    print(f"[caption ckpt] saved step={global_step}")

      
        if accum > 0:
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(prefix_params + gpt2_params, 1.0)

            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

        avg_train = running / max(1, len(train_loader))
        train_hist.append(avg_train)

        val_loss = evaluate(model, val_loader)
        val_hist.append(val_loss)

        print(f"[caption] epoch {epoch+1}: train_loss={avg_train:.4f} val_loss={val_loss:.4f}")

        save_ckpt(CAP_LAST_CKPT, model, optimizer, scheduler, scaler,
                  epoch + 1, global_step, train_hist, val_hist, best_val)

        if val_loss < best_val:
            best_val = val_loss
            save_ckpt(CAP_BEST_CKPT, model, optimizer, scheduler, scaler,
                      epoch + 1, global_step, train_hist, val_hist, best_val)
            print(">>> new CAPTION BEST saved")


if __name__ == "__main__":
    main()
