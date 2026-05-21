# API Smoke Test

Start the dashboard first:

```bash
trainlens serve --logs-dir ./logs --port 8765
```

Public first-run check:

```bash
curl http://localhost:8765/api/auth/setup-status
```

If setup is required, open:

```text
http://localhost:8765/setup
```

After logging in through the browser, use the dashboard normally. API endpoints
such as `/api/sessions` require authentication.

The notebook `notebooks/02_server_api_smoke.ipynb` contains a more complete
cookie-aware smoke test for:

- `GET /api/auth/setup-status`
- `GET /api/sessions`
- `GET /api/sessions/{session_id}`
- `GET /api/sessions/{session_id}/series`
- `GET /api/savings`

