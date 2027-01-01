import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from .state import DaedalusState
from .config import DaedalusConfig

class DaedalusLoss(nn.Module):
    def __init__(self, config: DaedalusConfig):
        super().__init__()
        self.config = config
        self.lm_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        final_state: DaedalusState,
        fas_targets: Optional[torch.Tensor] = None,
        trajectory: Optional[List] = None,
    ):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_lm = self.lm_loss(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

        loss_fas = torch.tensor(0.0, device=logits.device)
        if fas_targets is not None:
            loss_fas = F.mse_loss(final_state.fas, fas_targets)

        loss_id = final_state.identity_threat.mean() * 0.1

        total = loss_lm + 0.8 * loss_fas + loss_id

        return {
            "loss": total,
            "loss_lm": loss_lm.detach(),
            "loss_fas": loss_fas.detach(),
            "loss_id": loss_id.detach(),
        }
