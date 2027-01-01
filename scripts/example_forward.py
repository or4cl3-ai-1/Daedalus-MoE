"""
Minimal example showing how to instantiate DaedalusMoE
and run a forward / generate pass.

Note: Requires a compatible Hugging Face backbone that
exposes .last_hidden_state (most decoder models do).
"""

import torch
from transformers import AutoModel, AutoTokenizer
from daedalus_moe import DaedalusConfig, DaedalusMoE

def main():
    config = DaedalusConfig(
        hidden_size=4096,          # must match your backbone
        vocab_size=152064,         # must match tokenizer
        max_passes=2,
        fas_threshold=0.75,
    )

    # Replace with any causal model that returns last_hidden_state
    model_name = "Qwen/Qwen2.5-1.5B"   # small for demo; scale as needed
    print(f"Loading backbone: {model_name}")
    backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Keep config in sync
    config.hidden_size = backbone.config.hidden_size
    config.vocab_size = backbone.config.vocab_size

    model = DaedalusMoE(config, backbone)
    model.eval()

    text = "Design a self-contained agent runtime that never calls external APIs."
    inputs = tokenizer(text, return_tensors="pt")

    print("Running multi-pass forward...")
    with torch.no_grad():
        logits, trajectory, state = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            max_passes=2,
            return_trajectory=True,
        )

    print(f"Final FAS estimate : {state.fas.item():.3f}")
    print(f"Identity threat    : {state.identity_threat.item():.3f}")
    print(f"Passes executed    : {len(trajectory)}")
    print("Done.")

if __name__ == "__main__":
    main()
