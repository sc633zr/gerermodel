import os
import math
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from config import (
    INDEX_JSONL, SPLIT_JSON, SAVE_DIR, DEVICE,
    BATCH_SIZE, GRAD_ACCUM_STEPS, EPOCHS_EVENT, LR_EVENT,
    CKPT_EVERY_UPDATES, EVENT_LAST_CKPT, EVENT_BEST_CKPT
)
from soccer_dataset_event import SoccerEventDataset
from model_event import VideoEventClassifier
from utils_ckpt import save_ckpt, load_ckpt
from events import EVENT_NAMES, detect_event


def collate_fn(batch):
    return {
        "emb": torch.stack([b["emb"] for b in batch], 0),
        "event_id": torch.stack([b["event_id"] for b in batch], 0),
    }


def compute_train_weights_soft(train_records, device, w_min=0.85, w_max=1.30):
    """
    w = sqrt(mean_count / count)
    """
    counts = torch.zeros(len(EVENT_NAMES), dtype=torch.long)

    for r in train_records:
        ev = detect_event(r.get("text", ""))
        if ev in EVENT_NAMES:
            counts[EVENT_NAMES.index(ev)] += 1

    counts = counts.clamp(min=1)
    mean_c = counts.float().mean()

    w = torch.sqrt(mean_c / counts.float()).to(device)
    w = torch.clamp(w, min=w_min, max=w_max)

    other_id = EVENT_NAMES.index("other")
    w[other_id] = 0.4  # 0.1

    return w, counts


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0

    for b in loader:
        emb = b["emb"].to(DEVICE, non_blocking=True)
        y = b["event_id"].to(DEVICE, non_blocking=True)

        logits = model(emb)
        loss = loss_fn(logits, y)

        total_loss += float(loss.item())
        n += 1

        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())

    return total_loss / max(1, n), correct / max(1, total)


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_ds = SoccerEventDataset(INDEX_JSONL, SPLIT_JSON, split="train")
    val_ds   = SoccerEventDataset(INDEX_JSONL, SPLIT_JSON, split="val")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=DEVICE.startswith("cuda"),
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=DEVICE.startswith("cuda"),
        collate_fn=collate_fn
    )

    emb_dim = train_ds[0]["emb"].shape[1]
    model = VideoEventClassifier(emb_dim).to(DEVICE)

 
    class_w, counts = compute_train_weights_soft(train_ds.records, DEVICE)
    print(f"[event] train size={len(train_ds)}  val size={len(val_ds)}")
    print("Train counts:", {EVENT_NAMES[i]: int(counts[i]) for i in range(len(EVENT_NAMES))})
    print("Weights:", {EVENT_NAMES[i]: float(class_w[i]) for i in range(len(EVENT_NAMES))})

  
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_EVENT, weight_decay=0.01)

    updates_per_epoch = max(1, math.ceil(len(train_loader) / GRAD_ACCUM_STEPS))
    total_updates = updates_per_epoch * EPOCHS_EVENT

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.05 * total_updates),
        num_training_steps=total_updates,
    )

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (device_type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch, global_step, train_hist, val_hist, best_val = load_ckpt(
        EVENT_LAST_CKPT, model, optimizer, scheduler, scaler, map_location=DEVICE
    )
    if not math.isfinite(float(best_val)):
        best_val = float("inf")

    print(f"[event] resume epoch={start_epoch} step={global_step} best_val={best_val}")

    for epoch in range(start_epoch, EPOCHS_EVENT):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running = 0.0
        accum = 0

        for b in train_loader:
            emb = b["emb"].to(DEVICE, non_blocking=True)
            y = b["event_id"].to(DEVICE, non_blocking=True)

            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
                logits = model(emb)
                loss = loss_fn(logits, y) / GRAD_ACCUM_STEPS

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running += float(loss.item()) * GRAD_ACCUM_STEPS
            accum += 1

            if accum == GRAD_ACCUM_STEPS:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                accum = 0

                if global_step % CKPT_EVERY_UPDATES == 0:
                    save_ckpt(EVENT_LAST_CKPT, model, optimizer, scheduler, scaler,
                              epoch, global_step, train_hist, val_hist, best_val)
                    print(f"[event ckpt] step={global_step}")

        

        
        if accum > 0:
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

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

        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        val_hist.append(val_loss)

        print(f"[event] epoch {epoch+1}: train_loss={avg_train:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        save_ckpt(EVENT_LAST_CKPT, model, optimizer, scheduler, scaler,
                  epoch + 1, global_step, train_hist, val_hist, best_val)

        if val_loss < best_val:
            best_val = val_loss
            save_ckpt(EVENT_BEST_CKPT, model, optimizer, scheduler, scaler,
                      epoch + 1, global_step, train_hist, val_hist, best_val)
            print(">>> new EVENT BEST saved")


if __name__ == "__main__":
    main()
