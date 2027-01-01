from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class DaedalusState:
    fas: torch.Tensor                    # (batch,)
    recursion_budget: torch.Tensor       # (batch,)
    identity_threat: torch.Tensor        # (batch,)
    risk_flags: torch.Tensor             # (batch, risk_dim)
    monologue_summary: torch.Tensor      # (batch, summary_dim)
    vision_emb: torch.Tensor             # (batch, vision_dim)

    def to_dict(self):
        return {
            "fas": self.fas,
            "recursion_budget": self.recursion_budget,
            "identity_threat": self.identity_threat,
            "risk_flags": self.risk_flags,
            "monologue_summary": self.monologue_summary,
            "vision_emb": self.vision_emb,
        }

def init_state(batch_size: int, device: torch.device, config) -> DaedalusState:
    return DaedalusState(
        fas=torch.zeros(batch_size, device=device),
        recursion_budget=torch.full((batch_size,), max(config.max_passes - 1, 0), device=device, dtype=torch.long),
        identity_threat=torch.zeros(batch_size, device=device),
        risk_flags=torch.zeros(batch_size, config.risk_dim, device=device),
        monologue_summary=torch.zeros(batch_size, config.summary_dim, device=device),
        vision_emb=torch.zeros(batch_size, config.vision_dim, device=device),
    )
