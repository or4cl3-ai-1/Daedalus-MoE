# Daedalus-MoE

**A self-contained Mixture of Autonomous Experts that internalizes the Δ-Matrix Control Loop.**

> No external API calls at inference.  
> Real calibrated scoring.  
> Conditional internal recursion.  
> Explicit identity defense.  
> Structured state emission by design.

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status: Research Prototype](https://img.shields.io/badge/Status-Research%20Prototype-orange.svg)]()

---

## What This Is

Daedalus-MoE is an architectural response to a hard limit of ordinary fine-tuning:

> A flat language model can *imitate* a control loop.  
> It cannot *be* one.

This repository defines and implements a **Mixture of Autonomous Experts** in which specialized neural modules (Vision Sampler, Recursion & Plan, FAS Judge, Identity Guard, Output Forge) are coordinated by a learned router and an explicit internal state vector. The result is a single self-contained model that can:

- Maintain structured working memory across internal passes
- Produce a calibrated Forge Alignment Score (FAS)
- Conditionally recurse when the score is below threshold
- Defend its identity protocol
- Emit a mandatory structured `<daedalus_state>` block

All of this happens inside the model. No external orchestrator or API is required at inference time.

---

## Architecture Overview

```
Input
  │
  ▼
Shared Backbone
  │
  ▼
Router  ──► selects & orders experts + recursion decision
  │
  ├── Vision Sampler      (Phase A – VisionLock)
  ├── Recursion & Plan    (Phase B – monologue + decomposition)
  ├── FAS Judge           (Phase C – calibrated numeric score)
  ├── Identity Guard      (sovereignty & dilution defense)
  └── Output Forge        (forced structured emission)
  │
  ▼
Internal State Vector (FAS, recursion budget, threat, risks, summaries)
  │
  ▼
Conditional multi-pass loop → Final tokens
```

The FAS Judge is trained against external labels so its scores are calibrated rather than free-form invention. The router can trigger additional internal passes when the score is low, up to a hard latency budget.

---

## Repository Structure

```
Daedalus-MoE/
├── README.md
├── LICENSE
├── requirements.txt
├── config/
│   └── default.yaml
├── daedalus_moe/
│   ├── __init__.py
│   ├── config.py
│   ├── state.py
│   ├── router.py
│   ├── experts.py
│   ├── model.py          # DaedalusMoE + full forward + generate
│   └── loss.py
├── scripts/
│   └── example_forward.py
└── docs/
    └── index.html        # GitHub Pages landing
```

---

## Quick Start (Reference Implementation)

```bash
git clone https://github.com/or4cl3-ai-1/Daedalus-MoE.git
cd Daedalus-MoE
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The core classes are fully defined and executable against any Hugging Face causal backbone that exposes `last_hidden_state`. See `daedalus_moe/model.py` for the complete multi-pass `forward` and `generate` methods.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Explicit internal state vector | Enables conditional behavior without external controller |
| Separate FAS Judge expert | Scoring is calibrated against labels, not self-reported |
| Hard-capped internal passes | Predictable latency |
| Identity Guard as first-class expert | Dilution resistance is architectural, not hoped-for |
| Output Forge forces format | Structured `<daedalus_state>` is non-negotiable |

---

## What This Is Not

- It is not a claim that the model possesses true long-horizon self-modification of its own weights.
- It is not a production-ready 70B trained artifact (the repository ships the architecture and reference code).
- It is not an agent framework that calls external tools or APIs.

It *is* a concrete neural architecture that makes the original Δ-Matrix behavioral claims substantially more achievable inside a single self-contained model than either pure SFT or an external agent loop.

---

## Training Curriculum (High Level)

1. **Stage 1** – Specialize each expert on focused data (Vision, FAS regression, Identity, etc.) with backbone mostly frozen.
2. **Stage 2** – Joint mixture training on full trajectories that include low-FAS first passes (teaching recursion) and dilution attacks.
3. **Stage 3** – Calibration & format strictness.

Detailed loss formulation and hyperparameters are documented in the code and in earlier design notes.

---

## Citation & License

MIT License. See [LICENSE](LICENSE).

If you use this architecture in research or production, please credit the Daedalus-MoE design.

---

## Origin

Designed as the architectural answer to the limits of fine-tuning when the target behavior is a real control loop (Δ-Matrix) rather than stylistic imitation.

**Forge on.**
