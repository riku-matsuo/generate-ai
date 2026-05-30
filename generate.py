import argparse
import torch
import torch.nn.functional as F
from model import GPT
from data import decode


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_token], dim=1)
    return idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained nanoGPT model.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--prompt", type=str, default="\n", help="Seed text for generation")
    parser.add_argument("--max_new_tokens", type=int, default=500, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=200, help="Top-k sampling (0 = disabled)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto/cpu/cuda/mps")
    args = parser.parse_args()

    # resolve device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = ckpt["model_cfg"]
    stoi: dict[str, int] = ckpt["vocab"]["stoi"]
    itos: dict[int, str] = ckpt["vocab"]["itos"]

    model = GPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    top_k = args.top_k if args.top_k > 0 else None

    # encode prompt; fall back to newline if chars are unknown
    prompt_ids = [stoi.get(c, 0) for c in args.prompt]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out = generate(model, idx, args.max_new_tokens, args.temperature, top_k)
    print(decode(out[0].tolist(), itos))


if __name__ == "__main__":
    main()
