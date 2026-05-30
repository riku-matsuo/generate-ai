import math
import os
import time
import torch
from config import ModelConfig, TrainConfig
from data import get_batch, prepare_data
from model import GPT


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def get_lr(it: int, cfg: TrainConfig) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * it / cfg.warmup_iters
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: TrainConfig,
    model_cfg: ModelConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    results = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, model_cfg.block_size, cfg.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        results[split] = losses.mean().item()
    model.train()
    return results


def main() -> None:
    cfg = TrainConfig()
    model_cfg = ModelConfig()

    device = resolve_device(cfg.device)
    print(f"Using device: {device}")

    train_data, val_data, stoi, itos = prepare_data(cfg, model_cfg)

    os.makedirs(cfg.out_dir, exist_ok=True)

    iter_num = 0
    best_val_loss = float("inf")

    if cfg.resume_from is not None:
        print(f"Resuming from checkpoint: {cfg.resume_from}")
        ckpt = torch.load(cfg.resume_from, map_location=device)
        model_cfg = ckpt["model_cfg"]
        model = GPT(model_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        iter_num = ckpt["iter_num"] + 1
        best_val_loss = ckpt["best_val_loss"]
    else:
        model = GPT(model_cfg).to(device)

    if cfg.compile and hasattr(torch, "compile"):
        try:
            print("Compiling model with torch.compile...")
            model = torch.compile(model)
        except Exception as e:
            print(f"torch.compile failed ({e}), continuing without.")

    optimizer = model.configure_optimizers(cfg, device)
    if cfg.resume_from is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # initial eval to check starting loss
    losses = estimate_loss(model, train_data, val_data, cfg, model_cfg, device)
    print(
        f"step {iter_num}: train loss {losses['train']:.4f}, "
        f"val loss {losses['val']:.4f}"
    )

    t0 = time.time()
    model.train()

    for iter_num in range(iter_num, cfg.max_iters):
        lr = get_lr(iter_num, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_num > 0 and iter_num % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg, model_cfg, device)
            print(
                f"step {iter_num}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_cfg": model_cfg,
                    "train_cfg": cfg,
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                    "vocab": {"stoi": stoi, "itos": itos},
                }
                ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
                torch.save(ckpt, ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")

        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(cfg.gradient_accumulation_steps):
            x, y = get_batch(train_data, model_cfg.block_size, cfg.batch_size, device)
            _, loss = model(x, y)
            loss = loss / cfg.gradient_accumulation_steps
            loss.backward()

        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optimizer.step()

        if iter_num % cfg.log_interval == 0:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            lossf = loss.item() * cfg.gradient_accumulation_steps
            print(f"iter {iter_num}: loss {lossf:.4f}, lr {lr:.2e}, dt {dt*1000:.0f}ms")

    print("Training complete.")


if __name__ == "__main__":
    main()
