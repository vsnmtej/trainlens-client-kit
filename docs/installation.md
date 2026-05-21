# Installation

Install TrainLens from PyPI:

```bash
pip install trainlens-ai
```

Verify:

```bash
python -c "import trainlens; print('trainlens import ok')"
trainlens --help
```

Package name:

```text
trainlens-ai
```

Python import and CLI:

```text
trainlens
```

## Optional Extras

Install only the integrations you need:

```bash
pip install "trainlens-ai[torch]"
pip install "trainlens-ai[hf]"
pip install "trainlens-ai[lightning]"
pip install "trainlens-ai[wandb]"
pip install "trainlens-ai[mlflow]"
pip install "trainlens-ai[prometheus]"
pip install "trainlens-ai[otel]"
pip install "trainlens-ai[ml]"
```

## Local Dashboard

Run the dashboard:

```bash
trainlens serve --logs-dir ./logs --port 8765
```

Run training with instrumentation:

```bash
trainlens run --logs-dir ./logs --grad-diagnostics train.py
```

Open:

```text
http://localhost:8765
```

The dashboard is bundled in the Python package. Node.js is not required for
normal use.

## Remote Collector

On a server host:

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
  train.py
```

Serve the dashboard from the server logs:

```bash
trainlens serve --logs-dir /data/trainlens --port 8765
```

## Docker Image

If your TrainLens release includes a container image, use the exact image tag
provided with that release.

Collector only:

```bash
docker run --rm \
  --name trainlens-collector \
  -p 29765:29765 \
  -p 8000:8000 \
  -v trainlens-logs:/data/logs \
  -e TRAINLENS_TCP_BIND_HOST=0.0.0.0 \
  -e TRAINLENS_TCP_PORT=29765 \
  -e TRAINLENS_LOGS_DIR=/data/logs \
  ghcr.io/vsnmtej/trainlens:<version>-amd64
```

Collector plus dashboard:

```bash
docker run --rm \
  --name trainlens-server \
  -p 29765:29765 \
  -p 8000:8000 \
  -p 8765:8765 \
  -v trainlens-logs:/data/logs \
  -e TRAINLENS_TCP_BIND_HOST=0.0.0.0 \
  -e TRAINLENS_TCP_PORT=29765 \
  -e TRAINLENS_LOGS_DIR=/data/logs \
  -e TRAINLENS_START_SERVE=1 \
  -e TRAINLENS_SERVE_HOST=0.0.0.0 \
  -e TRAINLENS_SERVE_PORT=8765 \
  ghcr.io/vsnmtej/trainlens:<version>-amd64
```

Private GHCR images require registry credentials before the image can be
pulled. For RunPod, add a Container Registry Auth entry for `ghcr.io` and attach
it to the pod or template.

