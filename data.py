import os
import requests
import torch
from config import ModelConfig, TrainConfig

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)


def download_shakespeare(save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Downloading Shakespeare dataset to {save_path}...")
    response = requests.get(SHAKESPEARE_URL, timeout=30)
    response.raise_for_status()
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(response.text)
    print(f"Downloaded {len(response.text):,} characters.")


def build_vocab(text: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return chars, stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in text]


def decode(ids: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[i] for i in ids)


def prepare_data(
    cfg: TrainConfig,
    model_cfg: ModelConfig,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], dict[int, str]]:
    if not os.path.exists(cfg.data_path):
        download_shakespeare(cfg.data_path)

    with open(cfg.data_path, "r", encoding="utf-8") as f:
        text = f.read()

    chars, stoi, itos = build_vocab(text)
    model_cfg.vocab_size = len(chars)
    print(f"Vocab size: {model_cfg.vocab_size} characters")

    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    split = int(cfg.train_split * len(data))
    train_data = data[:split]
    val_data = data[split:]
    print(f"Train tokens: {len(train_data):,}  Val tokens: {len(val_data):,}")
    return train_data, val_data, stoi, itos


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
