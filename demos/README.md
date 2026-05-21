# Problem-Based Demos

These demos are small, synthetic training runs that make one TrainLens signal
easy to see. They are intended for local evaluation and client onboarding, not
for benchmarking.

Each demo should include:

- `README.md`: what the demo shows and how to run it
- `broken_train.py`: a realistic failure or bottleneck pattern
- `fixed_train.py`: a safer comparison run
- `expected-output.md`: what TrainLens should observe

Start with:

```bash
cd demos/gpu-idle
trainlens run --logs-dir ./logs --grad-diagnostics broken_train.py
trainlens run --logs-dir ./logs --grad-diagnostics fixed_train.py
```

The demos use synthetic data only. They do not include private datasets, model
weights, credentials, benchmark infrastructure, or internal TrainLens source
code.

