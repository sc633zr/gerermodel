import os
import torch

def save_ckpt(path, model, optimizer, scheduler, scaler,
              epoch, global_step, train_hist, val_hist, best_val):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        "epoch": epoch,
        "global_step": global_step,
        "train_hist": train_hist,
        "val_hist": val_hist,
        "best_val": best_val,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(ckpt, path)

def load_ckpt(path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu"):
    if not os.path.exists(path):
        return 0, 0, [], [], float("inf")

    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])

    if optimizer and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and ckpt.get("scheduler"):
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])

    return (
        int(ckpt.get("epoch", 0)),
        int(ckpt.get("global_step", 0)),
        ckpt.get("train_hist", []),
        ckpt.get("val_hist", []),
        float(ckpt.get("best_val", float("inf"))),
    )
