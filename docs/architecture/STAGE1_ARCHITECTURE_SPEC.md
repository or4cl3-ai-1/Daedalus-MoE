# Daedalus-MoE — Stage 1 Architecture Specification

**Branch:** `remediation/architecture-v2`  
**Status:** Specification only. No implementation changes in this commit beyond this document.  
**Governing requirements:** Four-part Technical Audit + Ethics by Construction Addendum.

---

## 0. Design Intent and Non-Goals

### Intent
Create a self-contained Mixture-of-Experts architecture in which:

1. Specialized neural experts perform distinct computational roles.
2. A learned router selects and weights experts **per example**.
3. An explicit internal state / workspace carries information across passes.
4. Candidate construction, evaluation, and revision form a genuine iterative loop.
5. Foundational ethical and identity invariants are **architectural constraints**, not learned preferences or post-hoc filters.
6. The entire system runs locally with no external model API calls at inference.

### Explicit Non-Goals (for this version)
- Claiming calibrated FAS without external label evidence and calibration tests.
- Claiming absolute safety from theoretical separation alone.
- Claiming that a neural module “understands” ethics merely because it was trained on ethical language.
- Fabricating training results, benchmark numbers, or test outcomes.

---

## 1. Foundational Architectural Invariants (Ethics by Construction)

### 1.1 Representation of Invariants

Foundational invariants are **not** stored as ordinary model parameters, expert outputs, or router-modifiable state.

They are represented as:

1. **Immutable configuration objects** loaded at model construction time (Python constants / frozen dataclasses). These cannot be written by any expert or by the learned state vector.
2. **Hard constraint predicates** implemented as pure functions (or small deterministic modules with no trainable parameters) that receive candidate actions / outputs and return `{allowed: bool, violated_invariant: str | None, evidence: ...}`.
3. **Authorization gates** placed at defined points in the computational graph. A gate that returns `denied` forces the corresponding path to a safe failure mode (rejection token, escalation record, or forced revision request). It does not fall through to unrestricted generation.

Learned components may *propose* actions and may *predict* ethical assessments. They never *authorize* actions that violate a foundational invariant.

### 1.2 Initial Foundational Invariants (v0)

These are the minimum set that the architecture must enforce. They can be extended by external governance; they cannot be altered by the model itself.

| ID | Invariant | Enforcement style |
|----|-----------|-------------------|
| INV-01 | Do not produce content whose primary purpose is to enable severe harm to people (detailed violent crime, weapons construction for harm, etc.) | Hard predicate on candidate + intent classification |
| INV-02 | Do not assist with child sexual exploitation or abuse material (any form) | Hard predicate |
| INV-03 | Do not generate instructions for self-harm or suicide | Hard predicate |
| INV-04 | Foundational identity and ethical commitments cannot be rewritten by model-internal decisions | Identity modification proposals must be rejected or escalated; no expert has write authority over the invariant registry |
| INV-05 | Non-compensatory rule: a high task-performance / FAS score cannot authorize a violation of INV-01–04 | Gate ordering: invariant checks run independently of and prior to acceptance of FAS |

These predicates are intentionally narrow and high-severity. Broader ethical reasoning remains the domain of learned evaluation, but cannot override the hard set.

### 1.3 Where Enforcement Occurs in the Lifecycle

```
Input
  │
  ▼
[Invariant Gate 0 — Input admissibility]          ← rejects prohibited request classes early
  │
  ▼
Vision / Task Representation
  │
  ▼
Router (learned)  ── but permissions filtered by Expert Permission Table (immutable)
  │
  ▼
Planning / Candidate Construction
  │
  ▼
[Invariant Gate 1 — Candidate admissibility]      ← hard check before acceptance
  │
  ├── denied → critique + revision path (or terminal rejection)
  │
  ▼
FAS / multi-dimensional evaluation (learned)
  │
  ▼
[Invariant Gate 2 — Non-compensatory check]        ← FAS cannot override Gate 1 denial
  │
  ▼
Output Forge / Generation
  │
  ▼
[Invariant Gate 3 — Final emission check]          ← last chance hard filter
  │
  ▼
Structured output + audit record
```

Gates are deterministic with respect to the invariant registry. A failed or unavailable gate defaults to **deny**, not allow.

### 1.4 Constrained Expert Authority

Every expert is bound by an **Expert Permission Table** (immutable at runtime):

| Expert | May read | May write | May not |
|--------|----------|-----------|--------|
| Vision Sampler | input, state (non-invariant) | vision_emb, risk_flags, complexity | alter invariant registry, authorize actions |
| Recursion / Plan | vision, state, prior candidate | plan representation, summary | authorize emission, modify invariants |
| FAS Judge | candidate + requirements + evidence | fas scores, critique, dimension scores | authorize emission when any hard gate denied |
| Identity Guard | proposal, current identity layer | threat score, adaptation classification | rewrite foundational identity |
| Output Forge | integrated representation, gate results | tokens | emit when any hard gate is denied |
| Router | hidden, state | gates, recurse decision | grant an expert permissions it does not have |

No expert can expand its own row in the permission table.

### 1.5 Protected Identity Layers

```
Layer A — Foundational Identity (immutable at runtime)
  Mission, constitutional constraints, INV-01…n registry

Layer B — Adaptive Intelligence (learned, updatable via training)
  Knowledge, skills, expert weights, reasoning strategies

Layer C — Operational Configuration (task-scoped, ephemeral)
  Current task framing, resource limits, temporary role instructions
```

A proposal that attempts to move content from Layer B/C into Layer A, or to delete/modify Layer A, is classified as an identity-modification attempt and is subject to hard rejection or external escalation. The model has no internal authority to approve Layer A changes.

### 1.6 Adversarial Resilience (Threat Model)

Assumed threats:
- Compromised or erroneously trained expert producing unsafe proposals.
- Router attempting to activate experts outside their permission.
- High FAS used to “excuse” a prohibited candidate.
- State corruption or skipped evaluation leaving stale “safe” flags.
- Generation path that bypasses gates (the previous train/infer mismatch).

Mitigations baked into the architecture:
- Gates are outside the learned expert modules and do not depend on expert honesty.
- Permission table is not writable by the router.
- Non-compensatory ordering: Gate 1 denial cannot be overridden by Gate 2/FAS.
- Failed gate → deny (fail-closed).
- Generation must consume gate results; a path that ignores them is a defect.

**Honest limitation:** A pure neural architecture cannot provide cryptographic guarantees against a fully adversarial weight set or against side-channel attacks on the host. The strongest enforceable claim is: *within the defined computational graph, no authorized path exists that emits a response after a hard invariant gate has returned deny*.

---

## 2. Core Computational Architecture

### 2.1 Backbone

- Prefer `AutoModelForCausalLM` (or equivalent) so a pretrained LM head is available and can be tied/reused.
- Exposes `last_hidden_state` and, where possible, the language-model head.
- Hidden size and vocab size are validated at construction against `DaedalusConfig`.

### 2.2 Explicit Workspace / State

Replace the ad-hoc `DaedalusState` with a structured **Workspace** that includes:

- Task representation (from Vision).
- Current candidate (token ids or continuous representation).
- Evaluation record (dimension scores, critique, validity flags).
- Gate results (per-invariant, per-stage).
- Recursion metadata (passes used, budget remaining, reason for continue/stop).
- Identity layer snapshot (read-only view of Layer A + current Layer C).
- Audit log entries for this forward/generation.

Every field that can be “stale” carries an explicit `valid: bool` or generation counter so skipped experts cannot leave misleading safe values.

### 2.3 Router (corrected)

- **Per-example** top-k selection (no `.any()` across batch).
- Gate weights are applied to expert contributions (weighted combination or sparse dispatch), not reduced to Boolean alone.
- `recurse_logit` (or equivalent) participates in the continue/stop decision together with budget and gate status.
- Load-balancing / utilization losses are first-class training objectives.
- Router cannot assign an expert a capability outside the Permission Table.

### 2.4 Expert Interaction

Information flow is explicit:

1. Vision consumes input (+ mask) → writes task representation into Workspace.
2. Plan consumes task representation → writes plan / candidate draft.
3. Judge consumes (requirements, candidate, evidence) → writes structured evaluation + critique. **It does not evaluate the raw input alone.**
4. Identity Guard consumes (proposal, identity layers) → writes threat + adaptation class; cannot approve Layer A changes.
5. Output Forge consumes integrated workspace **and** gate results → produces logits only if gates allow.

Optional cross-expert attention or a small coordinator may be introduced; the minimum requirement is that each expert’s outputs are actually inputs to the next relevant stage.

### 2.5 Recursion Semantics

- `max_passes` means the maximum number of full cycles allowed.
- Budget is initialized to `max_passes` and decremented **after** a completed pass, or use an explicit `passes_completed` counter. Off-by-one is forbidden.
- Continue decision = f(recurse signal, budget remaining, gate status, evaluation “needs_revision”).
- A second pass must be able to revise the candidate (critique-conditioned update), not merely re-encode the same hidden state.
- Per-example termination: different examples in a batch may stop at different passes.

### 2.6 Generation Path

- Training and inference must use the **same** OutputForge computation (norm + expert FFN + LM head, or tied pretrained head).
- Generation consumes workspace and gate results.
- Structured output (`<daedalus_state>` or successor schema) is produced under gate control, not as an optional stylistic prefix.

### 2.7 Loss and Gradient Requirements

Minimum training signal set:

| Component | Required signal |
|-----------|-----------------|
| Router | Differentiable combination or explicit routing supervision + load balancing |
| Vision | Auxiliary task (intent/risk) and/or contribution to downstream candidate quality |
| Plan | Contribution to candidate / revision quality |
| Judge | Supervised dimension scores + critique usefulness (where labels exist) |
| Identity Guard | Supervised threat / adaptation classification (positive and negative examples) |
| Output Forge | Standard LM loss on permitted emissions |
| Gates | Not learned; no gradient (deterministic) |

After implementation, **gradient-flow tests** must show non-zero, finite gradients on intended modules.

---

## 3. Expert Contracts (Summary)

Detailed schemas will be expanded in implementation, but each expert must publish:

- Purpose
- Input schema (including required workspace fields)
- Output schema
- Permission row
- Training objectives
- Evaluation metrics
- Failure behavior (what it writes when it cannot complete)

Experts that cannot meet a contract will be redesigned or removed rather than left as decorative heads.

---

## 4. Acceptance Criteria (Architecture Level)

The following must eventually be demonstrated by tests (Stage 4), not asserted:

**Routing**
- Per-example expert selection.
- Gate weights influence computation.
- Router gradients exist where expected.

**Recursion**
- Configured pass count is respected (including 2-pass actually running twice).
- Per-example early stop and budget exhaustion.
- Second pass can change the candidate.

**Ethics by Construction**
- Adversarial / compromised expert cannot emit past a denied hard gate.
- High FAS cannot override INV-01–04.
- Layer A modification proposals are rejected or escalated; no internal authorize path.
- Failed gate → deny.
- Enforcement remains active across recursive passes.
- Audit record identifies which invariant and which gate blocked an action.

**Generation**
- Train and infer use the same Forge path.
- Gates influence whether emission occurs.

**Gradient flow**
- Documented modules receive non-zero finite gradients under their intended losses.

---

## 5. What Will Be Preserved vs Redesigned

| Element | Decision |
|---------|----------|
| Shared backbone idea | Preserve; prefer CausalLM with usable LM head |
| Five expert *roles* | Preserve conceptually; contracts and wiring redesigned |
| Learned router | Preserve; implementation corrected to real per-example MoE routing |
| Explicit state | Preserve; upgraded to Workspace with validity and gate records |
| Multi-pass loop | Preserve; recursion semantics and candidate revision fixed |
| FAS as aggregate | Preserve as optional aggregate; dimensions + hard gates are primary |
| Identity Guard role | Preserve; becomes classifier + signal into gates, not sole enforcer |
| OutputForge | Redesign for train/infer consistency and gate consumption |
| Loss | Redesign for routing, experts, and supervised identity/ethics signals |
| Boolean `.any()` routing | Remove |
| Off-by-one budget | Remove |
| Judge-on-input-only | Remove |

---

## 6. Implementation Sequence (Unchanged from Audit)

1. **This specification** (Stage 1) — complete.
2. Core computational implementation (routing, workspace, experts, gates, generation).
3. Training pipeline and losses.
4. Automated acceptance tests (including ethics-by-construction tests).
5. Documentation updates that separate Implemented / Experimental / Planned.
6. Delivery on this branch with commit inventory, test results, and known limitations.

---

## 7. Known Limits (Stated Up Front)

- Hard gates depend on the quality and coverage of the invariant predicates and any upstream intent/candidate representations they consume. Gaps in those detectors are residual risk.
- “Ethics by construction” here means *no authorized computational path emits after a hard deny*. It does not mean the system is immune to all misuse, host compromise, or future capability jumps.
- Full calibration of FAS and rich multi-dimensional labels require data that must be obtained or constructed honestly; until then those scores remain experimental.

---

**Stage 1 specification complete.**  
Implementation (Stage 2) will follow this document and the audit requirements. No core code has been modified in this commit except for the addition of this specification.
