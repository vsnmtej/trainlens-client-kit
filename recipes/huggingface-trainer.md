# Recipe: Hugging Face Trainer

Use this when your training code already uses `transformers.Trainer`.

## Install

```bash
pip install "trainlens-ai[torch,hf]"
```

## Minimal Patch

Replace `Trainer` with `TrainLensTrainer`:

```python
from trainlens.integrations.huggingface import TrainLensTrainer

trainer = TrainLensTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=callbacks,
    trainlens_enabled=True,
)
```

Preserve the existing `TrainingArguments`, datasets, callbacks, metrics, and
launcher. Do not change batch size, optimizer, scheduler, precision, or
checkpointing just to add TrainLens.

## Run

```bash
trainlens serve --logs-dir ./logs --port 8765
trainlens run --logs-dir ./logs --grad-diagnostics train.py
```

For distributed Trainer runs:

```bash
trainlens run --logs-dir ./logs --grad-diagnostics train.py --nproc-per-node=4
```

Use the same process count your training environment expects.

## What TrainLens Can Observe

- slow steps and input wait
- memory trend and OOM risk patterns
- gradient NaN/Inf and gradient norm patterns
- rank skew when launched with multiple processes
- whether step time is dominated by compute or overhead

## What It Does Not Prove

TrainLens does not inspect private datasets or model weights. It observes
runtime telemetry and training signals emitted by the process.

## Rollback

Switch back to `transformers.Trainer` or set:

```bash
export TRAINLENS_DISABLED=1
```

