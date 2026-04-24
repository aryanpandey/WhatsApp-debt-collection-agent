# WhatsApp Debt Collection Agent (Localhost Simulator)

This repo now includes a full localhost web app so you can test the agent without connecting to WhatsApp.

## What you get

- Chat tab for borrower ↔ agent messages
- Observability tab with:
  - execution flow history
  - trace steps per turn
  - eval metrics and turn-level violations
  - model versions and model update log

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python run_localhost.py
```

Open:

`http://127.0.0.1:8000`

## Test

```bash
.venv/bin/python -m pytest
```

## API endpoints

- `GET /api/health`
- `GET /api/conversations`
- `GET /api/state?conversation_id=local-demo`
- `POST /api/chat`
- `POST /api/reset`

## Key implementation files

- [`src/local_runtime/web_app.py`](src/local_runtime/web_app.py)
- [`src/local_runtime/simulator.py`](src/local_runtime/simulator.py)
- [`src/local_runtime/ui/index.html`](src/local_runtime/ui/index.html)
- [`src/local_runtime/ui/app.js`](src/local_runtime/ui/app.js)
- [`run_localhost.py`](run_localhost.py)
