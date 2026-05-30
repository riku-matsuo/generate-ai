from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = True
    use_flash_attn: bool = True


@dataclass
class TrainConfig:
    data_path: str = "data/shakespeare.txt"
    train_split: float = 0.9
    batch_size: int = 64
    gradient_accumulation_steps: int = 1
    max_iters: int = 5000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_iters: int = 200
    lr_decay_iters: int = 5000
    min_lr: float = 3e-5
    eval_interval: int = 500
    eval_iters: int = 200
    log_interval: int = 100
    out_dir: str = "out"
    resume_from: str | None = None
    device: str = "auto"
    compile: bool = False
