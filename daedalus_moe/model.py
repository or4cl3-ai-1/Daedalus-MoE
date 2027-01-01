from typing import Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import DaedalusConfig
from .state import DaedalusState, init_state
from .router import Router
from .experts import (
    VisionSampler, RecursionPlan, FASJudge,
    IdentityGuard, OutputForge
)

class DaedalusMoE(nn.Module):
    def __init__(self, config: DaedalusConfig, backbone: nn.Module):
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.hidden_size = config.hidden_size

        state_dim = 1 + 1 + config.risk_dim + config.summary_dim + config.vision_dim

        self.router = Router(
            hidden_size=config.hidden_size,
            state_dim=state_dim,
            num_experts=5,
            top_k=config.top_k
        )

        self.experts = nn.ModuleDict({
            "vision": VisionSampler(config.hidden_size, config.expert_dim, config.vision_dim, config.risk_dim),
            "plan": RecursionPlan(config.hidden_size, config.expert_dim, config.summary_dim),
            "judge": FASJudge(config.hidden_size, config.expert_dim),
            "identity": IdentityGuard(config.hidden_size, config.expert_dim),
            "forge": OutputForge(config.hidden_size, config.expert_dim, config.vocab_size),
        })

        self.expert_names = ["vision", "plan", "judge", "identity", "forge"]
        self.fas_threshold = config.fas_threshold

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_passes: int = 2,
        return_trajectory: bool = False,
    ):
        device = input_ids.device
        batch_size = input_ids.size(0)

        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        state = init_state(batch_size, device, self.config)
        trajectory = []
        final_logits = None

        for p in range(max_passes):
            gates, recurse_logit, top_indices = self.router(hidden, state)
            expert_outs = {}
            current_hidden = hidden

            for idx, name in enumerate(self.expert_names):
                should_run = (gates[:, idx] > 0.1).any() or name in ("vision", "forge") or p == 0

                if should_run:
                    if name == "forge":
                        if p == max_passes - 1 or state.fas.mean() >= self.fas_threshold:
                            logits = self.experts["forge"](current_hidden, state, expert_outs)
                            final_logits = logits
                    else:
                        out, state = self.experts[name](current_hidden, state)
                        expert_outs[name] = out

            state.recursion_budget = state.recursion_budget - 1

            trajectory.append({
                "pass": p,
                "fas": state.fas.detach(),
                "threat": state.identity_threat.detach(),
                "gates": gates.detach(),
            })

            avg_fas = state.fas.mean().item()
            if avg_fas >= self.fas_threshold or p == max_passes - 1 or state.recursion_budget.min() <= 0:
                if final_logits is None:
                    final_logits = self.experts["forge"](current_hidden, state, expert_outs)
                break

            if "judge" in expert_outs:
                critique = expert_outs["judge"]["critique_emb"].unsqueeze(1)
                hidden = hidden + 0.1 * critique

        if return_trajectory:
            return final_logits, trajectory, state
        return final_logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_passes: int = 2,
        **kwargs
    ):
        device = input_ids.device
        batch_size = input_ids.size(0)

        logits, trajectory, state = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_passes=max_passes,
            return_trajectory=True
        )

        generated = input_ids.clone()
        past_key_values = None

        for _ in range(max_new_tokens):
            if past_key_values is None:
                outputs = self.backbone(
                    input_ids=generated,
                    attention_mask=attention_mask,
                    use_cache=True
                )
            else:
                outputs = self.backbone(
                    input_ids=generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                    attention_mask=attention_mask
                )

            past_key_values = outputs.past_key_values
            next_logits = self.experts["forge"].lm_head(outputs.last_hidden_state[:, -1, :])

            next_logits = next_logits / max(temperature, 1e-5)
            probs = F.softmax(next_logits, dim=-1)

            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / (sorted_probs.sum(dim=-1, keepdim=True) + 1e-8)

            next_token = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_idx.gather(-1, next_token)

            generated = torch.cat([generated, next_token], dim=-1)

            if hasattr(self.config, "eos_token_id") and (next_token == self.config.eos_token_id).all():
                break

            if attention_mask is not None:
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)
                ], dim=-1)

        return generated, state, trajectory
