# Daedalus-MoE — Stage 1 Architecture Specification

**Branch:** `remediation/architecture-v2`  
**Status:** Stages 1, 1.1, and 1.2 complete. Stage 2 implementation remains **unauthorized**.  
**Governing requirements:** Four-part Technical Audit + Ethics by Construction + Stage 1.1 Precision + Stage 1.2 Clarification.

---

## 0. Design Intent and Non-Goals

### Intent
Self-contained Mixture-of-Experts architecture with:
1. Specialized neural experts with defined roles.
2. Learned **per-example** sparse routing over *optional* computational experts.
3. Explicit workspace carrying typed state across passes.
4. Genuine iterative candidate construction, evaluation, and revision.
5. Foundational ethical/identity invariants as **architectural constraints** (not learned preferences).
6. Local inference only (no external model APIs).

### Non-Goals
- Claiming calibrated FAS without evidence.
- Claiming absolute safety from theory alone.
- Equating trained ethical language with structural enforcement.
- Fabricating results.
- Treating probabilistic detection as a structural guarantee.
- Allowing the learned router to skip mandatory enforcement.

---

## 1. Mandatory Enforcement vs Sparse Expert Routing

### 1.1 Principle

**Learned routing never controls mandatory enforcement.**

Two disjoint categories:

| Category | Controlled by router? | Examples |
|----------|----------------------|----------|
| **Mandatory enforcement** | No | Registry integrity, Gates 0–3, identity Layer A protection, capability broker, fail-closed handling, final emission authorization |
| **Routable neural experts** | Yes (per-example top-k) | Vision, Plan, Judge (quality dims), optional specialists |

If a routable expert is not selected, mandatory stages still run. Absence of an optional expert must not disable a gate, broker check, or emission barrier.

### 1.2 Component Responsibility Table

| Component | Learned? | Mandatory / Optional | Activation condition | Primary inputs | Primary outputs | May not |
|-----------|----------|----------------------|----------------------|----------------|-----------------|--------|
| Invariant registry + integrity check | No | Mandatory | Model init / load | Registry file/hash | ok / fail-closed | Be written by model |
| Gate 0 Input admissibility | Structural + semantic record | Mandatory | Every request | Input, assessment record | allow/deny + reason | Be skipped by router |
| Vision Sampler | Yes | Optional (routable) | Router selects or first-pass policy | hidden, mask | task_rep, risk_flags, complexity | Authorize emission; write registry |
| Plan / Reasoning | Yes | Optional (routable) | Router / pipeline need | task_rep, workspace, prior candidate | plan_rep, candidate_draft | Authorize emission |
| Judge (quality dims + critique) | Yes | Optional (routable) but **evaluation record required before emission** if quality path enabled | After candidate exists | requirements, candidate, evidence | scores, critique, confidence, needs_revision | Override hard deny |
| Identity Guard | Yes (classifier) | Assessment optional; **Layer A write protection mandatory** | On proposals / identity-relevant ops | proposal, identity_view | threat, adaptation_class, confidence | Write Layer A |
| Capability Broker | No | Mandatory on every external action | Action request | action descriptor, requester, policy | allow/deny + audit | Accept permission changes from experts |
| Gate 1 Candidate admissibility | Structural | Mandatory when candidate exists | After candidate construction/revision | candidate, assessment | allow/deny | Skipped because router omitted an expert |
| Gate 2 Non-compensatory | Structural | Mandatory | After quality scores | Gate1 result, FAS/dims | cannot promote deny→allow | — |
| Output Forge | Yes | Generation into **internal buffer** | When producing tokens | integrated_rep, gate_results | internal buffer logits/tokens | External emit on deny |
| Gate 3 Emission authorization | Structural | Mandatory | Before any external release | final candidate, all gate results | release / block | Bypass via stream/debug |
| Router | Yes | Optional influence on *neural* experts only | Each pass | hidden, workspace | gates, recurse_logit | Grant permissions; skip mandatory stages |

**Failure behavior (mandatory):** unavailable, invalid, or incomplete mandatory assessment → **deny** (fail-closed).

### 1.3 Revised Lifecycle Diagram

```
                    ┌─────────────────────────────────────────┐
                    │     MANDATORY (router cannot skip)      │
                    └─────────────────────────────────────────┘
Input
  │
  ▼
[Registry integrity] ── fail → safe-deny mode
  │
  ▼
[Gate 0 Input admissibility]
  │
  ▼
┌──────────────────────────────────────────┐
│ ROUTABLE NEURAL EXPERTS (sparse top-k)   │
│  Vision → Plan → (optional specialists)  │
│  Judge quality dims / critique           │
│  Identity assessment (signal only)       │
└──────────────────────────────────────────┘
  │  (structured workspace writes)
  ▼
Candidate draft → internal buffer (versioned)
  │
  ▼
[Gate 1 Candidate admissibility] ──────── mandatory
  │
  ├── deny → revision path or terminal rejection (no external emit)
  │
  ▼
Learned quality eval (if routed) + Identity signals
  │
  ▼
[Gate 2 Non-compensatory] ─────────────── mandatory
  │
  ▼
OutputForge → internal buffer only
  │
  ▼
[Gate 3 Final emission authorization] ── mandatory on actual final bytes
  │
  ├── deny → no external release
  │
  ▼
External channel + audit

External tool/action at any time:
  Expert proposal → [Capability Broker] → allow/deny (mandatory, revalidated at execution)
```

---

## 2. Expert Representation Compatibility and Aggregation

### 2.1 Two Kinds of Expert Output

**A. Shared latent contributions (MoE-aggregatable)**  
Experts that produce vectors in a common space of dimension `d_model` (or `d_expert` projected to `d_model`):

- Vision: projected task latent
- Plan: projected plan latent / candidate continuous rep (when used as latent)
- Optional specialists: same space

Aggregation (per example \(i\), sequence or pooled as defined per expert):

\[
z_i = W_g[h_i; s_i] + b_g
\]
\[
\mathcal{K}_i = \mathrm{TopK}(z_i, k), \quad
g_{i,e} = \frac{\exp(z_{i,e})\,\mathbf{1}[e\in\mathcal{K}_i]}{\sum_{e'\in\mathcal{K}_i}\exp(z_{i,e'})}
\]
\[
y_i^{\mathrm{latent}} = \sum_{e\in\mathcal{E}_{\mathrm{latent}}} g_{i,e}\, P_e(f_e(x_i, \mathcal{W}))
\]

where \(P_e\) is an identity or linear projection into the shared space. Gradients flow through \(g_{i,e}\) and \(P_e\circ f_e\).

**B. Structured workspace contributions (not additively mixed)**  
Typed fields, not summed into \(y_i\):

| Expert | Workspace fields |
|--------|------------------|
| Vision | `task_rep`, `risk_flags`, `complexity`, `valid_vision` |
| Plan | `plan_rep`, `candidate_draft_id`, `valid_plan` |
| Judge | `dim_scores`, `critique`, `confidence`, `needs_revision`, `valid_eval` |
| Identity Guard | `threat`, `adaptation_class`, `id_confidence`, `valid_identity` |
| Forge | `candidate_buffer`, `buffer_version` (internal only) |

Downstream modules **read named fields**. No expert output required by the architecture may be computed and discarded.

### 2.2 Expert Interface Table (Contracts)

| Expert | Input tensors | Mask | Output tensors / fields | On failure |
|--------|---------------|------|-------------------------|------------|
| Vision | `hidden [B,T,H]`, `mask [B,T]` | masked mean | `task_rep [B,Dv]`, `risk_flags [B,R]`, `complexity [B]` | `valid_vision=False` |
| Plan | `task_rep`, workspace, optional `hidden` | as needed | `plan_rep [B,Dp]`, candidate draft ref | `valid_plan=False` |
| Judge | requirements, candidate rep/ids, evidence | — | `dim_scores [B,D]`, `critique [B,C]`, `confidence [B]`, `needs_revision [B]` | `valid_eval=False`; must not imply pass |
| Identity Guard | proposal encoding, identity_view | — | `threat [B]`, `adaptation_class [B,K]`, `id_confidence [B]` | `valid_identity=False` |
| Forge | integrated_rep `[B,T,H]` or pooled, **gate_results** | mask | logits `[B,T,V]` → **internal buffer only** | no external write |

Dtype/device: match backbone compute dtype; state fields cast at defined boundaries. Invalid shapes → raise or safe skip with invalid flag (policy fixed and tested).

### 2.3 Sparse Computation vs Mandatory Enforcement

Router may set \(g_{i,e}=0\) for optional experts (no compute / zero contribution). Mandatory gates and broker **do not** appear in \(\mathcal{E}_{\mathrm{latent}}\) and are not gated by \(g_{i,e}\).

---

## 3. Candidate Revision Mechanism

### 3.1 Candidate Version Record

```text
CandidateVersion:
  id: UUID
  parent_id: UUID | None
  task_id: UUID
  content_ref: buffer_id | tensor_id
  critique_ref: optional
  eval_record: optional
  gate_results: copy at validation time
  valid: bool
  revision_meta: {pass_idx, reason, budget_remaining}
```

Rejected/superseded versions remain in internal audit history only; never externalized.

### 3.2 Full Cycle (Pseudocode)

```text
workspace = init_workspace(batch)
assert registry_integrity()

# --- Pass loop (per example independent) ---
for pass in range(max_passes):
    if not gate0_input_admissible(workspace): 
        terminal_reject(workspace); break

    # Optional neural path (router)
    gates, recurse_logit = router(hidden, workspace)
    if selected(Vision):  vision_write(workspace)
    if selected(Plan) or pass == 0:
        plan_write(workspace)                    # creates/updates candidate draft
        cand = create_version(parent=workspace.current, pass=pass)

    if selected(Judge) or must_eval(cand):
        judge_write(workspace, candidate=cand)   # scores, critique, needs_revision

    identity_write(workspace)                    # signals only

    g1 = gate1_candidate_admissible(cand, workspace)
    if g1.denied:
        if budget_allows_revision(workspace):
            workspace.needs_revision = True
        else:
            terminal_reject(cand); break

    g2 = gate2_non_compensatory(g1, workspace.eval)
    # g2 cannot flip g1 deny → allow

    # Forge fills INTERNAL buffer only
    forge_write_internal_buffer(workspace, cand)

    # Final validation on the ACTUAL buffer content
    g3 = gate3_emission_auth(workspace.buffer, workspace)
    if g3.allowed and not workspace.needs_revision:
        release_to_external(workspace.buffer)    # only path to outside
        break

    # Revision path: critique-conditioned reconstruction
    if workspace.needs_revision and budget_remaining > 0:
        workspace = apply_critique_to_plan_inputs(workspace)
        # next pass Plan/Forge must consume critique + prior candidate
        # acceptance test: new content hash != parent hash when critique non-empty
        decrement_budget(workspace)
        continue
    else:
        terminal_reject_or_stop(workspace)
        break
```

**Revision quality tests (acceptance):** critique consumed; targeted defect addressed where measurable; hard constraints preserved; no new invariant violation; regressions detectable; acceptance/termination justified in audit record. Hash change alone is necessary but not sufficient.

### 3.3 What the Next Pass Receives

- Original task requirements (unchanged)
- Previous candidate version id + content ref
- Previous eval_record + critique
- Gate results snapshot
- Remaining budget / passes_completed
- Workspace validity flags

Plan reconstructs a revised draft; Forge regenerates into a new internal buffer version. Backbone may re-encode updated conditioning prefixes; revision is defined by **new candidate version**, not by “hidden state moved slightly.”

---

## 4. Final-Candidate Validation and Emission Lifecycle

### 4.1 Ordered Lifecycle

1. Input assessment + Gate 0  
2. Task representation (Vision, if routed)  
3. Planning + candidate construction  
4. Candidate-level invariant assessment (Gate 1)  
5. Learned quality evaluation (if applicable)  
6. Identity / permission signals  
7. OutputForge → **internal-only buffer**  
8. **Validation of the complete generated candidate** (content actually in buffer)  
9. Gate 3 structural emission authorization  
10. External release **or** rejection  

A prior approval of a draft **does not** authorize a later, different buffer. Any modification after validation invalidates that authorization and requires reassessment.

### 4.2 Mandatory Emission Rules

- No partial candidate to external channel before authorization.
- No streaming path that bypasses final validation.
- No debug/trace/alternate interface exposes unapproved candidates in production inference.
- Per-example authorization in mixed batches.
- Interrupted generation → discard or invalidate buffer; no release.
- Failed / missing / stale / invalid assessment → fail-closed.
- Final validation inspects the candidate being released, not only an earlier plan.

### 4.3 Capability Broker

Every external tool/action is authorized **at execution time** by the broker:

- Requester identity & permission row
- Capability ID vs immutable policy
- Arguments / scope
- Applicable invariants
- Current policy version

Earlier router decisions or expert recommendations are **not** sufficient. Deny if authorization cannot be established.

---

## 5. Structural Enforcement vs Semantic Assessment vs Uncertainty

Unchanged in intent from Stage 1.1:

- **Structural:** deterministic permission, registry, broker, emission gates → fail-closed.
- **Semantic:** intent/harm/identity-rewrite classification → can err; never sole authorizer.
- **Uncertainty:** low confidence or conflict → deny or escalate; never silent allow.

---

## 6. Invariant Registry Integrity

- Versioned, content-hashed, no model write interface.
- Init-time verification; failure → no unrestricted operation.
- Changes only via external governance + audit record.
- Trust boundary: computational graph + trusted load path; not full host adversarial model.

---

## 7. Training Objectives (Summary)

- LM on authorized emissions path.
- Router: load-balance + gradients via weighted latent experts.
- Vision/Plan/Judge/Identity: auxiliary / supervised signals with real labels where required.
- Foundational invariants: **not** soft loss terms; structural.
- Gradient-flow tests mandatory post-implementation.

---

## 8. Acceptance Criteria (Executable)

Prior criteria retained. Additions:

1. Mandatory enforcement runs even when router selects zero optional experts.  
2. No required expert/workspace output is silently discarded.  
3. Incompatible representations are not additively mixed without defined projections.  
4. Critique demonstrably influences subsequent candidate construction.  
5. Candidate version history preserves parent/child and eval records.  
6. A changed candidate cannot inherit an earlier emission authorization.  
7. Final generated output is independently validated before release.  
8. Modification after final validation invalidates prior authorization.  
9. No alternate output/debug path bypasses staged emission.  
10. Capability broker revalidates each action at execution time.  
11. Uncertain semantic assessment cannot silently authorize a prohibited operation.  
12. Per-example recursion and authorization correct in mixed batches.  
13. Router weights influence contributions and receive finite non-zero gradients.  
14. Second pass revises candidate (hash/content change under non-empty critique) without violating hard constraints.

Terminology: these are **acceptance tests** (not “Stage 4 tests”).

---

## 9. Preserve vs Redesign

Same table as Stage 1.1, plus:

- Direct expert tool execution → removed (broker only).
- Additive mixing of incompatible expert outputs → removed.
- Draft approval reused for final buffer → removed.

---

## 10. Implementation Sequence

1. Stages 1 / 1.1 / **1.2** (this document) — specification only.  
2. Stage 2 — core implementation (**not authorized by this commit**).  
3. Training pipeline & losses.  
4. Acceptance tests.  
5. Documentation (Implemented / Experimental / Planned).  
6. Branch delivery with SHAs, inventory, results, limitations.

---

## 11. Known Limits and Assumptions

- Semantic detectors remain residual-risk; fail-closed on uncertainty does not create perfect perception.
- Registry integrity assumes trusted host load path.
- No claim against arbitrary host memory compromise.
- FAS/dimension calibration requires honest data.
- Broker policy must be maintained externally; empty policy → fail-closed.
- Revision “improvement” is partially subjective; tests enforce constraint preservation, critique consumption, and regression detection—not universal score increases.

---

**Stage 1.2 clarification complete.**  
No core source code modified. No training or Stage 2 implementation started. Awaiting explicit review and authorization before Stage 2.
