import torch
import torch.nn as nn
import torch.nn.functional as F
from .state import DaedalusState

class Router(nn.Module):
    def __init__(self, hidden_size: int, state_dim: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size + state_dim, num_experts)
        self.recurse_head = nn.Linear(hidden_size + state_dim, 1)

    def forward(self, hidden: torch.Tensor, state: DaedalusState):
        pooled = hidden.mean(dim=1)  # (batch, hidden)

        state_vec = torch.cat([
            state.fas.unsqueeze(-1),
            state.identity_threat.unsqueeze(-1),
            state.risk_flags,
            state.monologue_summary,
            state.vision_emb
        ], dim=-1)

        router_in = torch.cat([pooled, state_vec], dim=-1)
        logits = self.gate(router_in)
        recurse_logit = self.recurse_head(router_in).squeeze(-1)

        top_logits, top_indices = torch.topk(logits, min(self.top_k, self.num_experts), dim=-1)
        gates = torch.zeros_like(logits).scatter(-1, top_indices, F.softmax(top_logits, dim=-1))

        return gates, recurse_logit, top_indices
