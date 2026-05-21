# Recipe: DistributedDataParallel

Use this when your training loop uses PyTorch DDP.

## Install

```bash
pip install "trainlens-ai[torch]"
```

## Minimal Patch

Attach TrainLens to the real model before DDP wrapping:

```python
from trainlens.decorators import trace_model_instance, trace_step

model = MyModel().to(device)
trace_model_instance(model)

ddp_model = torch.nn.parallel.DistributedDataParallel(
    model,
    device_ids=[local_rank],
    output_device=local_rank,
)
```

Wrap one training step using the underlying model:

```python
for batch in dataloader:
    with trace_step(model):
        optimizer.zero_grad(set_to_none=True)
        outputs = ddp_model(batch["x"])
        loss = criterion(outputs, batch["y"])
        loss.backward()
        optimizer.step()
```

Preserve your existing `init_process_group`, sampler, rank setup, and launcher.

## Run

For a local single-node smoke test:

```bash
trainlens serve --logs-dir ./logs --port 8765
trainlens run --logs-dir ./logs --grad-diagnostics train.py --nproc-per-node=2
```

For real jobs, use the same process count and launcher shape you already use.

## What TrainLens Can Observe

- worst-rank versus median-rank step time
- rank skew
- input imbalance across ranks
- communication or synchronization symptoms when diagnostics are available
- memory and gradient health per process

## What It Does Not Prove

Rank skew does not automatically mean NCCL is the cause. It can also be
consistent with uneven input, host contention, dynamic batch sizes, or one rank
doing more work. Check TrainLens communication evidence before blaming
collectives.

## Rollback

Remove `trace_model_instance`, remove the `trace_step` block, or set:

```bash
export TRAINLENS_DISABLED=1
```

