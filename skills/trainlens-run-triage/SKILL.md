---
name: trainlens-run-triage
description: Use when a client has a TrainLens dashboard, API output, screenshot, or pasted run details and wants a quick, evidence-bound explanation of what matters and what to do next.
---

# TrainLens Run Triage

Use this skill to interpret an existing TrainLens run with minimal fiction.
Every claim must be grounded in TrainLens API output, dashboard text supplied by
the user, or command output collected during the current session.

## Source of Truth

Prefer structured TrainLens API output when available:

- `GET /api/auth/setup-status`
- `GET /api/sessions`
- `GET /api/sessions/{session_id}`
- `GET /api/sessions/{session_id}/series`
- `GET /api/savings`
- `GET /api/compare?s=id1,id2`

If API access is unavailable, use pasted dashboard text, screenshots, or command
output. If evidence is missing, say `unknown`.

## Rules

- Say "TrainLens observed" instead of "the cause is" unless the evidence is
  direct.
- Say "consistent with" instead of "definitely" for inferred explanations.
- Use `Watch` when the run completed cleanly and the signal is weak or still
  warming up.
- Do not invent root causes, model architecture, hidden logs, labels, user code,
  datasets, or infrastructure details.
- Do not ask for datasets, model weights, credentials, `.env` files, private
  source code, or full logs unless the user explicitly asks for code-level help.
- Separate what is observed from what it means.
- Give one safe next step and one optional comparison run. Avoid long lists.
- Keep the answer educational: explain the signal in plain language.

## Quick Workflow

1. Identify the evidence source:
   - API URL and authenticated access
   - pasted dashboard/API text
   - screenshot content
   - command output
2. If using API access, first call `/api/auth/setup-status`.
3. List sessions and choose the run to inspect:
   - the run named by the user, or
   - latest failed run, or
   - latest `needs label` / rules-vs-ML disagreement, or
   - latest run with strong diagnostic evidence, or
   - latest completed run
4. Read session detail and series data when available.
5. Produce the triage output format below.

## Output Format

```text
Run: <session_id or unknown>
Status: OK / Watch / Investigate / Urgent

What TrainLens observed:
- <exact signal or metric>
- <step window, rank, or confidence when available>

What this means:
- <plain-language explanation>

What it does not prove:
- <missing evidence or uncertainty>

Recommended next step:
- <one safe action>

Optional comparison run:
- <one focused comparison, if useful>
```

## Status Guide

- `OK`: run completed and TrainLens shows no material warning.
- `Watch`: weak, early, or non-fatal signal; continue if validation is stable.
- `Investigate`: strong diagnostic evidence, recurring signal, or failed run.
- `Urgent`: crash, NaN/Inf, OOM, hang, data corruption, or severe distributed
  imbalance that invalidates the run.

## Common Educational Explanations

GPU underutilization:

- Observed when GPU utilization is low relative to step time.
- Often consistent with input wait, small batches, CPU preprocessing, or host
  bottlenecks.
- Does not prove the dataloader is the cause unless dataloader/input wait is
  also high.

Loss oscillation:

- Observed when loss direction changes frequently.
- Can be normal early in training or with noisy batches.
- Becomes more concerning when validation is unstable, gradients spike, or loss
  diverges.

Memory growth:

- Observed when allocated memory rises over steps.
- Consistent with retention, growing sequence lengths, caching, or leaks.
- Does not prove OOM unless trend, peak memory, and device capacity support it.

DDP rank skew:

- Observed when one rank is consistently slower than peers.
- Consistent with input imbalance, host contention, or uneven batch work.
- Does not prove NCCL is the cause unless communication or collective evidence
  is present.

NaN/Inf:

- Treat as urgent when TrainLens observes non-finite loss or gradients.
- Safe first step is usually lower learning rate, gradient clipping, or checking
  mixed precision scaling, depending on what changed recently.

## Client Prompt

```text
Use the TrainLens run triage skill.

Look at my TrainLens dashboard/API output and summarize the latest run:
- What happened?
- Is it OK, watch, investigate, or urgent?
- What evidence supports that?
- What should I try next?
- What should I ignore for now?

Do not inspect datasets, model weights, credentials, or private source code.
Use only TrainLens diagnostics/API output unless I explicitly ask for code-level
help.
```

