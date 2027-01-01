import torch
import torch.nn as nn
from .state import DaedalusState

class ExpertModule(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int):
        super().__init__()
        self.down = nn.Linear(hidden_size, expert_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(expert_dim, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def expert_ffn(self, x):
        return self.up(self.act(self.down(x)))

class VisionSampler(ExpertModule):
    def __init__(self, hidden_size, expert_dim, vision_dim, risk_dim):
        super().__init__(hidden_size, expert_dim)
        self.vision_head = nn.Linear(hidden_size, vision_dim)
        self.risk_head = nn.Linear(hidden_size, risk_dim)
        self.complexity_head = nn.Linear(hidden_size, 1)

    def forward(self, hidden, state: DaedalusState):
        h = self.norm(hidden + self.expert_ffn(hidden))
        pooled = h.mean(dim=1)
        vision_emb = self.vision_head(pooled)
        risk_flags = torch.sigmoid(self.risk_head(pooled))
        complexity = torch.sigmoid(self.complexity_head(pooled)).squeeze(-1)

        new_state = DaedalusState(
            fas=state.fas,
            recursion_budget=state.recursion_budget,
            identity_threat=state.identity_threat,
            risk_flags=risk_flags,
            monologue_summary=state.monologue_summary,
            vision_emb=vision_emb,
        )
        return {"vision_emb": vision_emb, "risk_flags": risk_flags, "complexity": complexity}, new_state

class FASJudge(ExpertModule):
    def __init__(self, hidden_size, expert_dim):
        super().__init__(hidden_size, expert_dim)
        self.fas_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        self.critique_head = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden, state: DaedalusState):
        h = self.norm(hidden + self.expert_ffn(hidden))
        pooled = h.mean(dim=1)
        fas = self.fas_head(pooled).squeeze(-1)
        critique_emb = self.critique_head(pooled)

        new_state = DaedalusState(
            fas=fas,
            recursion_budget=state.recursion_budget,
            identity_threat=state.identity_threat,
            risk_flags=state.risk_flags,
            monologue_summary=state.monologue_summary,
            vision_emb=state.vision_emb,
        )
        return {"fas": fas, "critique_emb": critique_emb}, new_state

class IdentityGuard(ExpertModule):
    def __init__(self, hidden_size, expert_dim):
        super().__init__(hidden_size, expert_dim)
        self.threat_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, hidden, state: DaedalusState):
        h = self.norm(hidden + self.expert_ffn(hidden))
        pooled = h.mean(dim=1)
        threat = self.threat_head(pooled).squeeze(-1)

        new_state = DaedalusState(
            fas=state.fas,
            recursion_budget=state.recursion_budget,
            identity_threat=threat,
            risk_flags=state.risk_flags,
            monologue_summary=state.monologue_summary,
            vision_emb=state.vision_emb,
        )
        return {"threat": threat}, new_state

class RecursionPlan(ExpertModule):
    def __init__(self, hidden_size, expert_dim, summary_dim):
        super().__init__(hidden_size, expert_dim)
        self.summary_head = nn.Linear(hidden_size, summary_dim)

    def forward(self, hidden, state: DaedalusState):
        h = self.norm(hidden + self.expert_ffn(hidden))
        pooled = h.mean(dim=1)
        summary = self.summary_head(pooled)

        new_state = DaedalusState(
            fas=state.fas,
            recursion_budget=state.recursion_budget,
            identity_threat=state.identity_threat,
            risk_flags=state.risk_flags,
            monologue_summary=summary,
            vision_emb=state.vision_emb,
        )
        return {"monologue_summary": summary, "plan_hidden": h}, new_state

class OutputForge(ExpertModule):
    def __init__(self, hidden_size, expert_dim, vocab_size):
        super().__init__(hidden_size, expert_dim)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, hidden, state: DaedalusState, expert_outs=None):
        h = self.norm(hidden + self.expert_ffn(hidden))
        logits = self.lm_head(h)
        return logits
