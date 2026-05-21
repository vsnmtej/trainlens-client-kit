# TrainLens Client Kit

Public client-facing setup materials for evaluating TrainLens in a training
repository.

The examples, notebooks, and setup notes in this repository are licensed under
MIT. TrainLens itself, including the application, Python package, dashboard,
container images, models, backend services, trademarks, and private source
repositories, is proprietary software and is not licensed under MIT, Apache, or
any other open source license by this repository.

This repository contains:

- problem-based demos under `demos/`
- minimal runnable examples under `examples/`
- copy-paste integration recipes under `recipes/`
- diagnostic runbooks under `runbooks/`
- onboarding notebooks under `notebooks/`
- setup and run-triage skills under `skills/`
- short install and server smoke-test notes under `docs/`

The TrainLens package is installed from PyPI as `trainlens-ai`. The Python
import and CLI are both `trainlens`.

## Quick Start

Install the SDK and CLI:

```bash
pip install trainlens-ai
```

For PyTorch examples:

```bash
pip install "trainlens-ai[torch]"
```

Start the local dashboard in one terminal:

```bash
trainlens serve --logs-dir ./logs --port 8765
```

Run a small example in another terminal:

```bash
trainlens run --logs-dir ./logs --grad-diagnostics examples/basic_example.py
```

Open:

```text
http://localhost:8765
```

On first visit, create the initial admin account.

## Remote Collector

Use this when training runs on a GPU host and the dashboard runs on another
server.

On the server:

```bash
trainlens collect \
  --bind-host 0.0.0.0 \
  --bind-port 29765 \
  --logs-dir /data/trainlens
```

On the GPU training host:

```bash
trainlens run \
  --aggregator-host trainlens-server.example.com:29765 \
  --logs-dir ./logs \
  --grad-diagnostics \
  examples/basic_example.py
```

On the server, serve the dashboard from the collector logs:

```bash
trainlens serve --logs-dir /data/trainlens --port 8765
```

## Examples

Problem-based demo:

```bash
cd demos/gpu-idle
trainlens run --logs-dir ./logs --project gpu-idle-demo --grad-diagnostics broken_train.py
trainlens run --logs-dir ./logs --project gpu-idle-demo --grad-diagnostics fixed_train.py
```

Minimal examples:

```bash
trainlens run --logs-dir ./logs --grad-diagnostics examples/basic_example.py
trainlens run --logs-dir ./logs --grad-diagnostics examples/input-stall.py
```

Hugging Face Trainer example:

```bash
pip install "trainlens-ai[torch,hf]"
trainlens run --logs-dir ./logs --grad-diagnostics examples/hf-trainer-minimal.py
```

Distributed examples should be launched with the same process count you use in
your training environment. For a local smoke test:

```bash
trainlens run \
  --logs-dir ./logs \
  --grad-diagnostics \
  examples/ddp_example.py \
  --nproc-per-node=2
```

If your environment wraps distributed launch differently, keep your existing
launcher shape and only add TrainLens instrumentation or `trainlens run` where
appropriate.

## Recipes and Runbooks

Copy-paste integration recipes:

- `recipes/plain-pytorch.md`
- `recipes/huggingface-trainer.md`
- `recipes/ddp.md`

Diagnostic runbooks:

- `runbooks/gpu-underutilization.md`

## Agent Skills

Two optional skills are included for coding-agent workflows:

- `skills/trainlens-client-setup/SKILL.md`: helps add TrainLens to a training
  repository with a small, reviewable patch.
- `skills/trainlens-run-triage/SKILL.md`: explains an existing TrainLens run
  using evidence from API output, dashboard text, screenshots, or command
  output.

The triage skill is intentionally evidence-bound. It should say `unknown` when
evidence is missing and should not ask for datasets, model weights, credentials,
or private source code by default.

## Notebooks

- `notebooks/01_client_env_setup.ipynb`: verifies install, CLI, GPU visibility,
  and local commands.
- `notebooks/02_server_api_smoke.ipynb`: checks dashboard/server API reachability
  after `trainlens serve` is running.

## Safety

The examples use synthetic data only. They do not include private datasets,
model weights, credentials, benchmark infrastructure, or internal TrainLens
source code.

See `NOTICE.md` for the license boundary between this public client kit and the
proprietary TrainLens product.
