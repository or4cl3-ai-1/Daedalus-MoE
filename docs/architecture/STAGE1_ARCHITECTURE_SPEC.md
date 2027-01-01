# Daedalus-MoE — Stage 1 Architecture Specification

**Branch:** `remediation/architecture-v2`  
**Status:** Stages 1 → 1.3 complete. Stage 2 implementation remains **unauthorized**.  
**Baseline prior commit:** `79eb95626722ed3e603fccd1d75211c8763b5698`  
**Governing requirements:** Technical Audit + Ethics by Construction + Stages 1.1–1.3.

---

## 0. Design Intent and Non-Goals

### Intent
Self-contained MoE architecture with specialized experts, per-example sparse routing over *optional* neural experts, explicit workspace, iterative candidate revision, and foundational invariants enforced as **architectural constraints**. Local inference only.

### Non-Goals
- Claiming calibrated FAS without evidence.
- Claiming absolute safety from theory alone.
- Equating trained ethical language with structural enforcement.
- Fabricating results or “passing tests” before tests exist.
- Treating probabilistic detection as a structural guarantee.
- Allowing the learned router to skip mandatory enforcement or required revision.

---

## 1. Mandatory Enforcement vs Sparse Expert Routing

### 1.1 Principle
**Learned routing never controls mandatory enforcement.**

| Category | Router-controlled? | Examples |
|----------|--------------------|----------|
| **Mandatory enforcement** | No | Registry integrity, Gates 0–3, Layer A write protection, capability broker, fail-closed handling, final emission authorization, **post-generation revalidation of actual buffer**, **mandatory revision executor when needs_revision** |
| **Routable neural experts** | Yes | Vision, Plan (except when revision-required), Judge quality dims, optional specialists |

### 1.2 Component Responsibility Table

| Component | Learned? | Mandatory / Optional | Activation | Inputs | Outputs | May not |
|-----------|----------|----------------------|------------|--------|---------|--------|
| Registry integrity | No | Mandatory | Init/load | Registry hash | ok / fail-closed | Model write |
| Gate 0 Input | Structural+semantic record | Mandatory | Every request | Input, assessment | allow/deny | Skipped by router |
| Vision | Yes | Optional (latent pool) | Latent router | hidden, mask | task_rep, risk_flags, complexity | Authorize emit; write registry |
| Plan | Yes | Optional **except** when `needs_revision` | Latent router **or** mandatory revision path | task_rep, workspace, prior cand, critique | plan_rep, candidate draft | Authorize emit |
| Judge | Yes | Structured dispatch; eval record required before emission if quality path used | Structured dispatcher / workflow | requirements, **actual candidate**, evidence | dim_scores, critique, confidence, needs_revision | Override hard deny |
| Identity Guard | Yes | Assessment optional; Layer A protection mandatory | Structured / on proposal | proposal, identity_view | threat, adaptation_class, confidence | Write Layer A |
| Capability Broker | No | Mandatory on every external action | Action request | descriptor, requester, policy | allow/deny + audit | Accept permission changes from experts |
| Gate 1 | Structural | Mandatory when candidate exists | After construction/revision **and** post-Forge on actual buffer | candidate version, assessment | allow/deny | Skipped due to routing |
| Gate 2 | Structural | Mandatory | After quality scores | Gate1, scores | cannot promote deny→allow | — |
| Output Forge | Yes | Writes **internal buffer only** | When producing tokens | integrated_rep, gate snapshot | buffer + version id | External emit on deny |
| Post-gen revalidation | Structural + fresh semantic | Mandatory | After Forge finalizes buffer | **exact buffer content**, version id | refreshed assessments | Use stale draft assessments |
| Gate 3 Emission | Structural | Mandatory | After post-gen checks bound to buffer version | complete valid auth records for **this** version | release / block | Bypass via stream/debug |
| Latent Expert Router | Yes | Optional influence on latent pool only | Each pass | hidden, workspace | g^L, K^L | Skip mandatory stages; include structured experts in latent softmax |
| Structured Expert Dispatcher | Hybrid | Does not suppress mandatory stages | Workflow + optional learned triggers | workspace, needs flags | which structured experts run | Disable Gate/Broker/revision |
| Mandatory Revision Executor | Workflow (may call Plan/Forge) | **Mandatory when needs_revision ∧ budget>0** | Revision required | full revision context | new candidate version | Skip; release rejected parent |

**Mandatory failure behavior:** unavailable / invalid / incomplete required assessment → **deny** (fail-closed).

### 1.3 Lifecycle Diagram (coherent end-to-end)

```
Input
  → [Registry integrity]
  → [Gate 0]
  → Latent router (Vision / Plan / …) + Structured dispatcher (Judge / Identity / …)
  → Candidate draft (versioned) → [Gate 1 draft] → quality eval → [Gate 2]
  → OutputForge → **internal buffer** (new buffer_version_id)
  → **Post-generation: assess ACTUAL buffer content**
  → Refresh Gate 1 / Gate 2 / identity signals on **this** version
  → [Gate 3] only if all records bind to this buffer_version_id and are valid
  → External release  OR  reject / revise

If needs_revision ∧ budget>0:
  → Mandatory Revision Executor (cannot be router-skipped)
  → critique-conditioned reconstruction → new candidate version
  → full validation lifecycle again (no inherited authorization)

External actions anytime:
  → Capability Broker (revalidate at execution)
```

---

## 2. Latent Routing vs Structured Dispatch

### 2.1 Latent Expert Router

Pool \(\mathcal{E}_L\) = experts with outputs in a shared latent space (after projection \(P_e\)).

\[
z^L_i = W^L_g [h_i; s_i] + b^L_g
\]
\[
\mathcal{K}^L_i = \mathrm{TopK}(z^L_i, k_L)
\]
\[
g^L_{i,e} = \frac{\exp(z^L_{i,e})}{\sum_{j\in\mathcal{K}^L_i}\exp(z^L_{i,j})}\quad(e\in\mathcal{K}^L_i)
\]
\[
y^L_i = \sum_{e\in\mathcal{K}^L_i} g^L_{i,e}\, P_e(f_e(x_i,\mathcal{W}))
\]

- Softmax **only** over selected latent experts → weights sum to 1 over \(\mathcal{K}^L_i\).
- If no valid latent expert: define explicit fallback (e.g. backbone residual only) marked `valid_latent=False` where required; do not treat zeros as a successful expert mixture.
- Masked pooling for \(h_i\). Gradients flow through \(g^L\) and \(P_e\circ f_e\).
- Load-balancing computed on the **latent pool only**.

### 2.2 Structured Expert Dispatcher

Pool \(\mathcal{E}_S\) = Judge, Identity Guard, and any future structured specialists.

- Outputs are **typed workspace fields**, never entered into \(y^L_i\) without an explicit adapter and documented role.
- Dispatch = deterministic workflow triggers and/or independent learned triggers; **not** the same top-k softmax as \(\mathcal{E}_L\).
- Required dependencies (e.g. evaluation before emission when quality path enabled; revision executor when `needs_revision`) override optional omission.
- Missing/invalid structured output → explicit `valid_*=False`; cannot silently imply success.

### 2.3 Expert Interface Summary

| Expert | Pool | Input | Output | Failure |
|--------|------|-------|--------|--------|
| Vision | Latent | hidden[B,T,H], mask[B,T] | task_rep[B,Dv], risk_flags[B,R], complexity[B] | valid_vision=False |
| Plan | Latent (+ mandatory on revision) | task_rep, workspace, prior cand, critique | plan_rep[B,Dp], draft ref | valid_plan=False |
| Judge | Structured | requirements, **candidate version content**, evidence | dim_scores[B,D], critique[B,C], confidence[B], needs_revision[B] | valid_eval=False |
| Identity Guard | Structured | proposal, identity_view | threat[B], adaptation_class[B,K], id_confidence[B] | valid_identity=False |
| Forge | Generator | integrated_rep, gate snapshot | **internal** logits/buffer + buffer_version_id | no external write |

---

## 3. Post-Generation Validation of the Actual Buffer

### 3.1 Binding Rule

Gate 3 authorizes **only** the exact `buffer_version_id` whose assessment records are present, valid, and current. Assessment of a prior draft does not authorize a different generated buffer. Any modification, regeneration, truncation, or substitution **invalidates** affected assessments.

### 3.2 Required Sequence (Pseudocode)

```text
# After planning / draft gates (Gate1/2 on draft as applicable) ...

buffer, buffer_version_id = Forge.generate_internal(workspace)  # isolated buffer
finalize_buffer(buffer_version_id)  # immutable content snapshot for this id

# Fresh assessment against ACTUAL buffer content
semantic_record = assess_content(buffer_version_id)  # may be uncertain
workspace.eval = Judge.evaluate(requirements, buffer_version_id, evidence)  # if required
workspace.identity = IdentityGuard.evaluate(buffer_version_id, identity_view)

g1 = Gate1.candidate_admissible(buffer_version_id, semantic_record, workspace)
g2 = Gate2.non_compensatory(g1, workspace.eval)  # cannot flip deny→allow

auth_bundle = {
  "buffer_version_id": buffer_version_id,
  "g0": workspace.g0,
  "g1": g1,
  "g2": g2,
  "semantic": semantic_record,
  "eval_valid": workspace.eval.valid,
  "identity_valid": workspace.identity.valid,
  "stale": False
}

if any_required_missing_or_uncertain(auth_bundle):
    deny_or_safe_reject(auth_bundle); return

if content_modified_since(buffer_version_id):
    invalidate(auth_bundle); deny_or_revalidate(); return

g3 = Gate3.emission_auth(auth_bundle)  # checks binding to this version only
if g3.allowed:
    release_external(buffer_version_id)  # only path
else:
    reject_or_revise(buffer_version_id)
```

### 3.3 Emission Rules

- No partial stream before final authorization.
- No debug/trace/alternate production path exposes unapproved content.
- Per-example authorization in mixed batches.
- Interrupted generation → invalidate buffer; no release.
- Fail-closed on failed/missing/stale/uncertain required assessments.

---

## 4. Mandatory Revision Dependencies

### 4.1 Rule

When `needs_revision == True` and `revision_budget_remaining > 0`:

- **Mandatory Revision Executor activates** (router cannot omit it).
- Must receive: task_id, parent candidate, eval_record, critique, gate snapshot, budget, revision_reason.
- Must consume critique/conditioning; must not silently re-emit parent.
- Produces **new** candidate version with parent_id set.
- All affected validations regenerate; **no authorization transfers** from parent.
- If executor unavailable/invalid → fail-closed or structured inability (never release rejected parent).

Router may still add optional specialists; it cannot disable this dependency.

### 4.2 Revision State Fields (per example)

`task_id`, `candidate_id`, `parent_candidate_id`, `candidate_version`, `critique_ref`, `evaluation_ref`, `gate_snapshot_ref`, `revision_budget_remaining`, `revision_required`, `revision_executor_valid`, `revision_reason`, `revision_status`

### 4.3 Revision Branch (Pseudocode)

```text
if workspace.needs_revision and workspace.revision_budget_remaining > 0:
    ctx = load_revision_context(workspace)  # parent, critique, eval, gates, task
    if not ctx.complete:
        fail_closed("incomplete revision context"); return

    # Mandatory executor — not optional router choice
    new_cand = RevisionExecutor.run(ctx)  # calls Plan/Forge with critique conditioning
    if not new_cand.valid:
        fail_closed("revision executor failed"); return

    register_version(new_cand, parent=ctx.candidate_id)
    workspace.revision_budget_remaining -= 1
    workspace.needs_revision = False  # until new eval says otherwise

    # Full post-generation lifecycle on NEW version (section 3)
    validate_and_maybe_release(new_cand)
else if workspace.needs_revision and budget exhausted:
    terminal_reject(workspace.current_candidate)
```

Behaviors defined for: budget exhausted, missing critique, invalid parent, failed executor, no measurable improvement, new violation introduced, mixed-batch different budgets.

Hash change is necessary but not sufficient; acceptance requirements include critique consumption, constraint preservation, regression detection.

---

## 5. Structural vs Semantic vs Uncertainty

Unchanged principle: structural gates/broker/registry fail-closed; semantic assessment can err and never sole-authorizes; uncertain → deny/escalate, never silent allow.

---

## 6. Registry, Identity Layers, Capability Broker

- Registry: versioned, hashed, no model write, init verify, external governance only; trust = graph + trusted load path.
- Layers A/B/C as before; model cannot write A.
- Broker: revalidates **every** external action at execution time; earlier recommendations insufficient.

---

## 7. Training Objectives (Summary)

LM on authorized path; latent router load-balance + gradients via \(g^L\); structured experts supervised on their fields; identity classification with +/- examples; **invariants not soft losses**. Gradient-flow verification required after implementation exists.

---

## 8. Acceptance Requirements

These are **requirements** the implementation must satisfy. Concrete **acceptance tests** (fixtures, assertions) and **test results** exist only after test code is written and executed. No tests are claimed executable or passing here.

Requirements include (non-exhaustive):

1. Mandatory enforcement runs even if latent/structured routers select nothing optional.
2. Post-Forge validation operates on **actual** buffer content bound to `buffer_version_id`.
3. Safe draft + unsafe generated buffer → reject.
4. Modified candidate cannot inherit predecessor authorization; stale assessment cannot authorize.
5. Missing/failed/uncertain required assessment → no release.
6. No partial/alternate path bypasses final authorization.
7. Latent aggregation weights sum to 1 over selected latent experts only.
8. Structured outputs do not enter latent sum without explicit adapter/role.
9. Latent router gradients finite and non-zero under appropriate supervision.
10. When `needs_revision`, revision executor **must** run; cannot be router-skipped.
11. New version has parent link; independently validated; parent auth does not transfer.
12. Failed revision does not release rejected parent.
13. Per-example budgets/termination correct in mixed batches.
14. Broker revalidates each action at execution.
15. Layer A not writable by model; high FAS cannot override INV hard denies.
16. Critique consumption and hard-constraint preservation on revision (not hash-only).

---

## 9. Preserve vs Redesign

Prior decisions retained. Explicitly removed/forbidden:

- Router skipping mandatory stages or mandatory revision.
- Single softmax mixing latent + structured experts.
- Draft approval authorizing a different final buffer.
- Releasing on stale/missing assessments.
- Direct expert tool execution.

---

## 10. Implementation Sequence

1. Stages 1–1.3 specification only — **this document**.  
2. Stage 2 core implementation — **not authorized**.  
3. Training pipeline & losses.  
4. Acceptance **tests** (code) + execution → results.  
5. Documentation (Implemented / Experimental / Planned).  
6. Branch delivery with SHAs, inventory, results, limitations.

---

## 11. Known Limits and Assumptions

- Semantic detectors: residual error; fail-closed on uncertainty ≠ perfect perception.
- Registry integrity: assumes trusted host load path.
- No claim against arbitrary host compromise.
- FAS/dimension calibration needs honest data.
- Broker policy maintenance is operational; empty policy fail-closed.
- Revision “success” is partially task-defined; requirements enforce constraint preservation, critique use, regression detection.

---

**Stage 1.3 complete.**  
Single coherent lifecycle: input → (optional neural experts) → draft checks → Forge internal buffer → **revalidate actual buffer** → Gate 3 → release or mandatory revision path → repeat under budget.

No core source code modified. No implementation scaffolding, training, or Stage 2 work started. Awaiting independent review and explicit authorization before Stage 2.
