# Runbook: GPU Underutilization

Use this when TrainLens shows low GPU utilization, bursty GPU utilization, or
"GPU underutilized" messaging.

## Status

Start with `Watch` unless the run is failing, costs are high, or utilization is
persistently low across repeated runs.

## What TrainLens Observed

Collect these fields from the dashboard or API:

- GPU utilization now, p50, and p95
- step-time breakdown
- dataloader/input wait
- host CPU and RAM
- batch element count or sequence-length signal, if recorded
- GPU memory usage and trend
- whether the run completed, failed, or needs a label

## What It Means

Low GPU utilization means the GPU was not busy for much of the observed window.
It is consistent with one or more of:

- slow dataloader or preprocessing
- batch size too small for the GPU
- CPU or storage bottleneck
- dynamic batches with uneven work
- frequent synchronization or logging
- model too small for the hardware

It does not prove the dataloader is the cause unless TrainLens also shows high
input wait or non-compute step time.

## First Safe Action

Run one short comparison with the same model and data, changing only the most
likely input bottleneck.

Examples:

```bash
# Increase dataloader workers if the current run uses 0 or 1 workers.
python train.py --num-workers 4
```

```bash
# Temporarily disable expensive augmentation if the input pipeline is suspect.
python train.py --augment false
```

```bash
# Increase batch size only if memory headroom is clear.
python train.py --batch-size <larger_value>
```

Change one variable at a time so the comparison is interpretable.

## Optional Comparison Run

Run:

```bash
trainlens run --logs-dir ./logs --project gpu-util-check --grad-diagnostics train.py
```

Then compare:

- GPU utilization p50/p95
- input wait
- total step time
- forward/backward/optimizer share
- memory headroom

## Ignore For Now

Ignore single-step dips if:

- the run completed cleanly
- p95 GPU utilization is healthy
- validation is stable
- TrainLens does not show input wait, rank skew, or memory pressure

## Escalate

Move from `Watch` to `Investigate` when:

- low utilization is persistent across runs
- input wait dominates step time
- one DDP rank is consistently slower
- CPU or RAM is saturated
- step time is getting worse over time
- the run is too expensive to let continue

## Triage Summary Template

```text
Status: Watch / Investigate

TrainLens observed:
- GPU utilization: <now/p50/p95>
- Input wait: <value or unknown>
- Step bottleneck: <phase or unknown>

What this means:
- Low GPU utilization is consistent with <input wait/small batch/CPU bottleneck/unknown>.

What it does not prove:
- It does not prove the dataloader is the root cause unless input wait is high.

Recommended next step:
- Run one short comparison changing only <one setting>.
```

