# Recipe: Plain PyTorch

Use this when you own the training loop.

## Install

```bash
pip install "trainlens-ai[torch]"
```

## Minimal Patch

```python
from trainlens.decorators import trace_step

for batch in dataloader:
    batch = move_to_device(batch, device)

    with trace_step(model):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch["x"])
        loss = criterion(outputs, batch["y"])
        loss.backward()
        optimizer.step()
```

Keep exactly one batch-level training unit inside `trace_step(model)`.

## Optional Batch Size Signal

For variable-size batches, record a non-mutating element count:

```python
from trainlens import on_batch_elements

on_batch_elements(step=step, element_count=int(tokens_in_batch))
```

Examples of useful element counts:

- tokens
- pixels
- patches
- point-cloud points
- examples after dynamic filtering

Do not change sampling, bucketing, or batch size just to emit this signal.

## Run

```bash
trainlens serve --logs-dir ./logs --port 8765
trainlens run --logs-dir ./logs --grad-diagnostics train.py
```

## What TrainLens Can Observe

- step time
- dataloader or input wait
- forward/backward/optimizer timing
- memory trend
- gradient NaN/Inf or norm issues when diagnostics are enabled
- GPU and host utilization

## Rollback

Set:

```bash
export TRAINLENS_DISABLED=1
```

Or remove the `trace_step` block and dependency.

