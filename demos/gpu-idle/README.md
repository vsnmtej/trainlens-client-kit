# Demo: Why Is My GPU Idle?

This demo shows a common training bottleneck: the GPU is ready, but the input
pipeline is slow. The model is intentionally simple and the data is synthetic,
so the signal is easy to inspect.

## Install

```bash
pip install "trainlens-ai[torch]"
```

## Start the Dashboard

In one terminal:

```bash
trainlens serve --logs-dir ./logs --port 8765
```

Open:

```text
http://localhost:8765
```

## Broken Run

In another terminal:

```bash
trainlens run --logs-dir ./logs --project gpu-idle-demo --grad-diagnostics broken_train.py
```

The broken run simulates slow per-sample preprocessing inside the dataset. On a
GPU machine, TrainLens should show low or uneven GPU utilization and input wait
or step-time overhead that is large relative to model compute.

## Fixed Run

```bash
trainlens run --logs-dir ./logs --project gpu-idle-demo --grad-diagnostics fixed_train.py
```

The fixed run uses pre-generated tensors so the training step spends more time
on model compute and less time waiting for input.

## What This Demonstrates

TrainLens can separate "the GPU is idle" from "training is slow" by showing
where step time goes. This helps decide whether to tune data loading, batch
size, CPU preprocessing, or model compute.

## What This Does Not Prove

This demo does not prove your real workload has a dataloader problem. It shows
what the pattern looks like. In a real run, confirm with TrainLens evidence:
dataloader/input wait, CPU/RAM, batch-size behavior, and step breakdown.

