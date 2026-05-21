---
name: trainlens-client-setup
description: Use when setting up TrainLens in a client training repository, including environment verification, framework-specific instrumentation, collector/dashboard server setup, and API smoke validation.
---

# TrainLens Client Setup

Use this skill to add TrainLens to an existing client training repository with a
small, reviewable patch and a short verification run.

## Source of Truth

This skill is grounded in the current TrainLens client documentation. Before
making setup decisions, read the latest GitBook pages when available and the
repo-local quick-start material:

- Installation: `docs/installation.md`
- API smoke test: `docs/api-smoke.md`
- Examples: `examples/README.md`
- Client environment notebook: `notebooks/01_client_env_setup.ipynb`
- Server/API smoke notebook: `notebooks/02_server_api_smoke.ipynb`

Treat the commands in this skill as quick-start examples. If the hosted docs or
repo-local docs disagree with this skill, follow the hosted docs and flag this
skill as stale. When those docs change, update this skill and the onboarding
notebooks in the same docs-sync change.

## Rules

- Keep the client's training behavior unchanged.
- Do not upload or print datasets, model weights, credentials, `.env` files, or
  private source code.
- Ask which entry point to instrument if there are multiple plausible training
  scripts.
- Do not change batch size, optimizer, scheduler, precision, checkpointing,
  distributed topology, or launcher behavior unless explicitly asked.
- Do not enable auto-termination by default.
- Prefer a branch or patch over silent edits to production training code.
- Prefer a short smoke run over a full training run.
- MCP is not required for installation. If the client asks for agent-readable
  training insights, use a read-only MCP/API path that exposes TrainLens
  diagnostics and never exposes datasets, weights, secrets, or private source.

## Discovery

Inspect the repository for:

- package manager: `requirements.txt`, `pyproject.toml`, `poetry.lock`,
  `uv.lock`, `environment.yml`, Dockerfiles
- training entry points: `train.py`, `main.py`, scripts under `scripts/`,
  `src/`, `training/`, `examples/`, or job configs
- framework: plain PyTorch, DDP, Hugging Face Trainer, PyTorch Lightning, FSDP,
  PEFT/LoRA, or a custom launcher
- server topology: local dashboard only, remote collector, container, or
  Kubernetes
- expected smoke-test command and any existing test command

## Install

Use the project's existing dependency manager. Package name is `trainlens-ai`;
Python import and CLI are `trainlens`.

Common choices:

```bash
pip install trainlens-ai
pip install "trainlens-ai[torch]"
pip install "trainlens-ai[hf]"
pip install "trainlens-ai[lightning]"
pip install "trainlens-ai[ml]"
```

Verify:

```bash
python -c "import trainlens; print('trainlens import ok')"
trainlens --help
```

## Instrumentation Patterns

Plain PyTorch:

```python
from trainlens.decorators import trace_step
from trainlens import on_batch_elements

for step, batch in enumerate(dataloader):
    with trace_step(model):
        outputs = model(batch["x"])
        loss = criterion(outputs, batch["y"])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    # Optional for variable-size data: tokens, points, patches, or examples.
    on_batch_elements(step=step, element_count=int(batch["x"].numel()))
```

Only add `on_batch_elements` when the batch has a meaningful per-step element
count. It should observe the batch; it must not change sampling, bucketing, or
batch size.

Hugging Face Trainer:

```python
from trainlens.integrations.huggingface import TrainLensTrainer
```

Replace `Trainer` with `TrainLensTrainer` and pass
`trainlens_enabled=True`. Preserve the existing `TrainingArguments`, datasets,
callbacks, and metrics.

PyTorch Lightning:

```python
from trainlens.integrations.lightning import TrainLensCallback

trainer = L.Trainer(callbacks=[TrainLensCallback(), *existing_callbacks])
```

DDP/FSDP:

- Preserve the existing launcher and distributed initialization.
- Keep one training step inside `trace_step(model)`.
- Use `--nproc-per-node` only when the existing local launch path expects it.
- Add `--grad-diagnostics` only for diagnostic runs.

## Server Setup

Local single-host:

```bash
trainlens serve --logs-dir ./logs --port 8765
trainlens run --logs-dir ./logs --grad-diagnostics train.py
```

Remote collector:

```bash
trainlens collect --bind-host 0.0.0.0 --bind-port 29765 --logs-dir /data/trainlens
trainlens run --aggregator-host trainlens-server.example.com:29765 --logs-dir ./logs --grad-diagnostics train.py
trainlens serve --logs-dir /data/trainlens --port 8765
```

Important ports:

- `29765/tcp`: telemetry collector
- `8765/http`: dashboard and FastAPI
- `8000/http`: internal collector REST/metrics in Kubernetes mode

## API Smoke

Base URL defaults to `http://localhost:8765`.

Public first-run check:

```text
GET /api/auth/setup-status
```

Authenticated checks after setup/login:

```text
GET /api/sessions
GET /api/sessions/{session_id}
GET /api/sessions/{session_id}/series
GET /api/savings
GET /api/compare?s=id1,id2
```

If setup is required, have the client create the first admin account through
the dashboard `/setup` page or through the documented auth setup endpoint. Do
not invent or hard-code credentials.

## Configuration

Common environment variables:

- `TRAINLENS_DISABLED=1`: disable instrumentation
- `TRAINLENS_LOGS_DIR=./logs`: telemetry directory
- `TRAINLENS_SESSION_ID=<id>`: stable session identifier
- `TRAINLENS_MODEL_NAME=<name>`: display name
- `TRAINLENS_PROJECT=<project>`: project grouping
- `TRAINLENS_COLLECTOR=host:29765`: remote collector
- `TRAINLENS_EMITTER_ENABLED=1`: enable emitter bus
- `TRAINLENS_SECURE_COOKIES=1`: secure cookies for HTTPS dashboard deployments

## Verification Output

End with:

- files changed
- dependency change
- training command to run
- server or collector command to run
- API smoke result
- whether MCP/API access is needed for follow-up agent analysis
- rollback path
- unresolved risks or manual steps
- whether this skill matched the current GitBook/docs references or needs a
  sync update
