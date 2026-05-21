# Examples

Run examples through TrainLens:

```bash
trainlens run --logs-dir ./logs --grad-diagnostics examples/basic_example.py
```

| Example | Use this for |
| --- | --- |
| `basic_example.py` | Plain PyTorch training loop instrumentation |
| `input-stall.py` | Dataloader/input wait diagnosis |
| `hf-trainer-minimal.py` | Hugging Face Trainer integration |
| `ddp_example.py` | DistributedDataParallel instrumentation |
| `fsdp_gpu_example.py` | FSDP instrumentation on CUDA GPUs |

These examples use synthetic data only.

