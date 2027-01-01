from dataclasses import dataclass

@dataclass
class DaedalusConfig:
    # Backbone
    hidden_size: int = 4096
    vocab_size: int = 152064
    intermediate_size: int = 11008

    # Experts
    expert_dim: int = 2048
    risk_dim: int = 16
    vision_dim: int = 256
    summary_dim: int = 256
    top_k: int = 2

    # Control
    max_passes: int = 2
    fas_threshold: float = 0.75

    # Sequence
    max_seq_len: int = 8192
    eos_token_id: int = 151645   # adjust per tokenizer
