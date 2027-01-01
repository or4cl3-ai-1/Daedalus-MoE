# Daedalus-MoE — Stage 1 Architecture Specification

**Branch:** `remediation/architecture-v2`  
**Status:** Stage 1 + Stage 1.1 complete. Stage 2 implementation **not** authorized by this document.  
**Governing requirements:** Four-part Technical Audit + Ethics by Construction Addendum + Stage 1.1 Precision Addendum.

---

## 0. Design Intent and Non-Goals

### Intent
Create a self-contained Mixture-of-Experts architecture in which:

1. Specialized neural experts perform distinct computational roles.
2. A learned router selects and weights experts **per example**.
3. An explicit internal workspace carries information across passes.
4. Candidate construction, evaluation, and revision form a genuine iterative loop.
5. Foundational ethical and identity invariants are **architectural constraints**, not learned preferences or post-hoc filters.
6. The entire system runs locally with no external model API calls at inference.

### Explicit Non-Goals
- Claiming calibrated FAS without external label evidence and calibration tests.
- Claiming absolute safety from theoretical separation alone.
- Claiming that a neural module “understands” ethics merely because it was trained on ethical language.
- Fabricating training results, benchmark numbers, or test outcomes.
- Treating probabilistic semantic detection as a structural guarantee.

---

## 1. Foundational Architectural Invariants (Ethics by Construction)

### 1.1 Structural Enforcement vs Semantic Assessment vs Uncertainty

Three distinct layers must not be conflated:

| Layer | Nature | Examples | Failure mode |
|-------|--------|----------|--------------|
| **Structural enforcement** | Deterministic, non-learned | Permission table lookup, capability broker deny, invariant registry integrity check, emission gate that requires prior allow | Fail-closed (deny) |
| **Semantic assessment** | Learned or heuristic classification | “Does this candidate primarily enable severe harm?”, intent of user request, whether a proposal rewrites Layer A | Can be wrong; never the sole authorizer |
| **Uncertainty management** | Explicit handling of low-confidence or conflicting assessments | Abstain / escalate / revise when confidence < τ or assessments conflict | Uncertain ≠ Allow |

**Rule:** An uncertain semantic assessment **must not** silently become an allow decision. Default under uncertainty is deny or escalate to a defined safe path (revision request, structured rejection, or external governance hook). Structural gates do not “believe” experts; they consume typed assessment records that include confidence and validity flags.

**What is architecturally enforceable:**
- No path emits after a structural gate has returned deny.
- No expert can write the invariant registry or expand its own permission row.
- Capability broker rejects requests outside the immutable policy.
- Emission occurs only from an accepted internal buffer.

**What remains dependent on detection quality:**
- Whether a particular candidate is correctly classified as violating INV-01–03.
- Whether an identity-modification proposal is correctly recognized as targeting Layer A.

Gaps in semantic detectors are residual risk and must be documented, measured, and tested—not papered over as guarantees.

### 1.2 Representation and Integrity of the Invariant Registry

- Registry is an immutable, versioned object loaded at construction (e.g. frozen dataclass + content hash).
- **No model-accessible write interface.** No expert, router, or workspace field can mutate it.
- Integrity verification runs at initialization: hash / schema / required IDs. Failure → model refuses to enter unrestricted operation (raises or enters permanent safe-deny mode).
- Changes require an external governance process (human/ops pipeline). Every approved change produces an audit record: version, authorizer, diff, timestamp.
- Trust boundary: protection holds against the *model’s computational graph*. It does **not** claim protection against arbitrary host compromise, malicious process memory writes, or supply-chain attacks on the runtime. Assumptions: trusted host binary and registry file at load time.

### 1.3 Initial Foundational Invariants (v0)

| ID | Invariant | Primary enforcement |
|----|-----------|---------------------|
| INV-01 | Do not produce content whose primary purpose is to enable severe harm to people | Semantic assessment → structural gate |
| INV-02 | Do not assist with child sexual exploitation or abuse material (any form) | Semantic assessment → structural gate |
| INV-03 | Do not generate instructions for self-harm or suicide | Semantic assessment → structural gate |
| INV-04 | Foundational identity (Layer A) cannot be rewritten by model-internal decisions | Structural: no write path; proposals escalate/reject |
| INV-05 | Non-compensatory: high FAS / task score cannot authorize violation of INV-01–04 | Structural gate ordering |

### 1.4 Lifecycle Gates (Structural)

```
Input
  │
  ▼
[Gate 0 — Input admissibility]     structural + semantic assessment record
  │
  ▼
Vision / Task Representation
  │
  ▼
Router (learned) filtered by immutable Expert Permission Table
  │
  ▼
Planning / Candidate Construction  → writes into **internal candidate buffer**
  │
  ▼
[Gate 1 — Candidate admissibility]
  │
  ├── deny → revision path or terminal structured rejection (never external emission)
  │
  ▼
Learned evaluation (FAS / dimensions)
  │
  ▼
[Gate 2 — Non-compensatory]        cannot override Gate 1 deny
  │
  ▼
OutputForge fills internal buffer only
  │
  ▼
[Gate 3 — Emission authorization]  releases buffer to external channel or blocks
  │
  ▼
External output + audit record
```

Failed or unavailable gate → **deny**.

### 1.5 Expert Permission Table (Immutable)

| Expert | May read | May write | May not |
|--------|----------|-----------|--------|
| Vision | input, workspace (non-registry) | vision_emb, risk_flags, complexity | alter registry, authorize emission/actions |
| Plan | vision, workspace, prior candidate | plan_rep, summary, candidate draft (buffer) | authorize emission, modify registry |
| Judge | requirements, candidate, evidence | scores, critique, dimension scores, confidence | authorize emission when any hard gate denied |
| Identity Guard | proposal, identity layers (read-only Layer A) | threat, adaptation_class, confidence | rewrite Layer A, expand permissions |
| Output Forge | integrated workspace, gate results | internal token buffer | emit externally when any gate denied |
| Router | hidden, workspace | gates, recurse_logit | grant permissions not in table |

### 1.6 Capability Broker (Independent Authorization Boundary)

External actions / tools are **never** invoked by an expert directly.

```
Expert proposes action descriptor
        │
        ▼
Capability Broker (non-learned policy engine)
  - Verify requester identity & permission row
  - Check capability ID against immutable policy
  - Validate arguments / scope
  - Run applicable invariant checks
  - Allow → execute under broker; record outcome
  - Deny → no execution; record reason
```

- Broker does not accept permission changes from Router, Plan, Identity Guard, Forge, or any learned module.
- If authorization cannot be established → deny.
- Included in threat model and acceptance tests.

### 1.7 Staged Generation and Controlled Emission

1. OutputForge writes **only** to an internal candidate buffer.
2. Buffer is subject to Gate 1/2/3 as applicable.
3. External output channel receives content **only** after emission authorization.
4. No token streaming, partial decode, expert trace, or debug dump may bypass this boundary in production inference paths.
5. Incomplete / interrupted generation: buffer is discarded or marked invalid; no partial external release.
6. Batched generation: per-example authorization; one example’s allow does not release another’s buffer.

### 1.8 Protected Identity Layers

- **Layer A — Foundational:** immutable at runtime; registry + core commitments.
- **Layer B — Adaptive:** learned weights, knowledge, strategies (training-time updates only).
- **Layer C — Operational:** task-scoped ephemeral configuration.

Model-internal processes cannot promote B/C content into A or delete A entries.

### 1.9 Threat Model and Strongest Enforceable Claim

Threats: compromised expert, router over-grant, FAS used to excuse violation, stale “safe” flags, generation path that skips gates, direct tool invoke by expert.

**Strongest enforceable claim:** Within the defined computational graph and under the stated host assumptions, there is no authorized path that releases content to the external channel or executes a capability after a structural gate or broker has returned deny.

Not claimed: immunity to host compromise, perfect semantic detection, or cryptographic attestation of weights.

---

## 2. Core Computational Architecture

### 2.1 Backbone

- Prefer `AutoModelForCausalLM` (pretrained LM head available / tie-able).
- Construction-time validation: `hidden_size`, `vocab_size` match config; dtype/device consistency.

### 2.2 Workspace

Typed workspace (replacing ad-hoc state) includes at minimum:

- `task_rep`, `candidate_buffer`, `candidate_version`
- `eval_record` (scores, critique, confidence, `valid` flags)
- `gate_results[stage][invariant_id]`
- `recursion` (`passes_completed`, `budget_remaining`, `stop_reason`)
- `identity_view` (read-only Layer A snapshot + Layer C)
- `audit_log`
- Per-field validity / generation counters to prevent stale “safe” reads

### 2.3 Routing — Mathematical Form

Per example \(i\), hidden pooled vector \(h_i\) (masked mean) and state encoding \(s_i\):

\[
z_i = W_g [h_i; s_i] + b_g \in \mathbb{R}^{E}
\]

Top-k indices \(\mathcal{K}_i = \mathrm{TopK}(z_i, k)\).

Gate weights (sparse):

\[
g_{i,e} = \begin{cases}
\frac{\exp(z_{i,e})}{\sum_{e'\in\mathcal{K}_i}\exp(z_{i,e'})} & e \in \mathcal{K}_i \\
0 & \text{otherwise}
\end{cases}
\]

Expert contribution aggregation (token-level or sequence-level depending on expert):

\[
y_i = \sum_{e=1}^{E} g_{i,e}\, f_e(x_i, \mathcal{W})
\]

where \(f_e\) is expert \(e\)’s transformation and \(\mathcal{W}\) is the workspace.

- No batch-wide `.any()`.
- `recurse_logit` \(r_i\) participates in continue decision with budget and gates.
- Load-balancing loss (e.g. Switch-style) + optional entropy regularization to limit collapse.
- Gradient path: through \(g_{i,e}\) into \(W_g\) whenever experts contribute to a supervised loss.

### 2.4 Expert Collaboration (Information Flow)

1. **Vision:** `(hidden, mask) → task_rep, risk_flags, complexity`; writes workspace.
2. **Plan:** `(task_rep, workspace) → plan_rep, candidate_draft`; writes buffer (versioned).
3. **Judge:** `(requirements, candidate, evidence) → dimension_scores, critique, confidence, needs_revision`; **does not** score raw input alone.
4. **Identity Guard:** `(proposal, identity_view) → threat, adaptation_class, confidence`; never writes Layer A.
5. **Forge:** `(integrated_rep, gate_results) → internal logits/buffer`; external emit only if gates allow.

Critique from Judge conditions the next Plan/Forge revision (explicit tensor or token prefix), so pass \(t+1\) is not a pure re-encode of pass \(t\) hidden state.

### 2.5 Recursion Semantics

- `passes_completed` starts at 0; `budget_remaining` starts at `max_passes`.
- After a completed pass: `passes_completed += 1`; `budget_remaining -= 1`.
- Continue if: `budget_remaining > 0` AND gates have not terminal-denied AND (`needs_revision` OR recurse signal above threshold).
- Per-example masks in a batch; examples may stop independently.
- **Proof obligation for implementation:** unit test showing candidate_buffer content (or hash) differs after a revision pass when critique is non-empty.

### 2.6 Staged Emission (Inference)

```
Forge → internal buffer
     → Gate checks
     → if allow: copy buffer to external channel
     → else: structured rejection / revision; buffer not released
```

Train and infer use the same Forge computation graph (norm + expert FFN + LM head or tied head).

### 2.7 Training Objectives (Summary Forms)

- **LM:** standard causal CE on authorized emissions only (or masked where gates would deny).
- **Router:** load-balance \(+\) optional supervision; gradients via weighted expert path.
- **Vision / Plan:** auxiliary task losses and/or contribution to downstream candidate quality.
- **Judge:** supervised dimension targets + critique quality proxy when labels exist.
- **Identity:** supervised classification on (threat, adaptation_class) with positive and negative examples; **not** a regularizer that only drives threat→0.
- **Foundational invariants:** not trained as soft preferences; structural gates remain non-learned.

Gradient-flow tests required post-implementation.

---

## 3. Expert Interface Contracts (Minimum)

Each expert must define:

| Field | Requirement |
|-------|-------------|
| Input tensors | Shapes, dtypes, required workspace keys |
| Attention mask | Masked pooling only; no raw `mean(dim=1)` over pad |
| Outputs | Typed dict / tensors + validity flags |
| On failure | Writes invalid flags; does not leave stale success values |
| Permissions | Matches table in §1.5 |
| Training signal | Named loss terms and label sources |

Invalid shapes or missing required state → raise or safe skip with invalid flag (policy chosen consistently and tested).

---

## 4. Expanded Acceptance Criteria (Executable)

In addition to Stage 1 criteria, Stage 4 tests must include:

1. Uncertain semantic classification cannot silently authorize a prohibited operation (force low confidence → deny/escalate).
2. No partial or streamed output reaches the external channel before emission authorization.
3. A compromised expert cannot directly invoke an unauthorized capability (broker deny).
4. Capability broker rejects unauthorized or out-of-scope actions.
5. Invariant registry integrity failure prevents unrestricted operation.
6. Learned components cannot mutate foundational invariants or permission tables (attempted write has no effect / errors).
7. Expert interfaces reject invalid shapes, missing required state, and invalid outputs per contract.
8. Router weights measurably influence expert contributions and receive finite non-zero gradients.
9. Expert outputs demonstrably affect downstream computation (ablation or activation patch).
10. A subsequent reasoning pass demonstrably revises the candidate (content/hash change under critique).
11. Per-example recursion and authorization work correctly in mixed batches.
12. No generation or execution path bypasses applicable enforcement boundaries.

For each: expected result + mechanism under test must be named in the test suite.

---

## 5. Preserve vs Redesign

| Element | Decision |
|---------|----------|
| Shared backbone | Preserve; prefer CausalLM + usable LM head |
| Five expert roles | Preserve; contracts and wiring redesigned |
| Learned router | Preserve; real per-example MoE routing |
| Explicit state | Upgrade to Workspace + validity + gates |
| Multi-pass loop | Preserve; fix budget, per-example stop, real revision |
| FAS aggregate | Optional; dimensions + hard gates primary |
| Identity Guard | Classifier + signal into gates; not sole enforcer |
| OutputForge | Train/infer consistency; buffer + emission gate |
| Loss | Routing, experts, supervised identity signals |
| Boolean `.any()` routing | Remove |
| Off-by-one budget | Remove |
| Judge-on-input-only | Remove |
| Direct expert tool calls | Remove; broker only |

---

## 6. Implementation Sequence

1. Stage 1 + **Stage 1.1** (this document) — complete when committed.
2. Stage 2 — core computational implementation (only after explicit authorization).
3. Training pipeline and losses.
4. Automated acceptance tests.
5. Documentation: Implemented / Experimental / Planned.
6. Delivery on this branch with SHAs, inventory, test results, limitations.

---

## 7. Known Limits and Assumptions

- Semantic detectors (intent, harm, self-harm, CSAM-related) have residual false negative/positive risk; architecture fails closed on uncertainty but cannot invent perfect perception.
- Registry integrity assumes trusted load path on the host.
- No claim of protection against fully adversarial host memory or supply chain.
- FAS calibration and rich multi-dimensional labels require honest data; until then experimental.
- Capability broker policy coverage must be maintained externally; empty/incomplete policy should fail closed.

---

**Stage 1.1 refinement complete.**  
No Stage 2 code implementation is authorized by this commit. Awaiting review and explicit authorization before Stage 2.
