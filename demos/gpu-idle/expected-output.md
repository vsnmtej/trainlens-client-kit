# Expected TrainLens Output

The exact values depend on your machine, GPU, and background load. Treat these
as evidence patterns, not fixed thresholds.

## Broken Run

Expected observations:

- GPU utilization is low, bursty, or lower than expected for the model.
- Input wait or non-compute step time is large relative to forward/backward.
- Step time is dominated by waiting for the next batch.
- CPU may show activity while the GPU waits.

Educational interpretation:

```text
TrainLens observed low GPU utilization together with slow input delivery.
This is consistent with a dataloader or preprocessing bottleneck.
It does not prove your real workload has the same problem; this demo injects
the stall intentionally.
```

## Fixed Run

Expected observations:

- More time is spent in forward/backward/optimizer.
- Input wait drops compared with `broken_train.py`.
- GPU utilization should improve on a GPU host.

Educational interpretation:

```text
TrainLens observed a better compute/input balance after removing artificial
per-sample delay. The comparison supports input pipeline tuning as the right
next step for this synthetic bottleneck.
```

## If You Do Not Have a GPU

The scripts still run on CPU, but the GPU utilization signal will be absent or
zero. You can still inspect step timing and input wait, but this demo is most
useful on a GPU host.

