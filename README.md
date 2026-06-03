# Loss Analysis Tool

**On-Prem Spreadsheet Loss Intelligence** — Upload CSV/XLSX files, get AI-powered root cause analysis and interactive dashboards. Runs 100% on-premises via HP ZGX Nano.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Browser (Upload Tab → Dashboard Tab)                    │
└──────────────┬──────────────────────────────┬────────────┘
               │ HTTP                         │ Chart.js
┌──────────────▼──────────────────────────────▼────────────┐
│  FastAPI (server.py)                                      │
│  ├─ Upload: accept CSV/XLSX, store per-session            │
│  ├─ Profile: pandas descriptive stats, null rates,        │
│  │           correlations, loss column detection           │
│  ├─ Analyze: send profiles → LLM → structured JSON        │
│  └─ Charts: generate Chart.js data from LLM suggestions   │
└──────────────┬───────────────────────────────────────────┘
               │ OpenAI-compatible API
┌──────────────▼───────────────────────────────────────────┐
│  vLLM (Qwen3.6-35B-A3B + DFlash speculative decoding)    │
│  Draft model: z-lab/Qwen3.6-35B-A3B-DFlash               │
└──────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Download models (first time only)

```bash
chmod +x download_models.sh start.sh
./download_models.sh
```

### 2. Launch

```bash
./start.sh
```

Open `http://<YOUR_ZGX_NANO_IP>:8080` in your browser.

### 3. Use

1. **Upload Tab** — Drag & drop CSV/XLSX files (up to 50 MB each)
2. Click **Analyze Files**
3. **Dashboard Tab** — View loss drivers, anomalies, charts, and recommendations

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_URL` | `http://172.17.0.1:8081` | vLLM endpoint (Docker host bridge) |
| `VLLM_MODEL` | `Qwen/Qwen3.6-35B-A3B` | Model name for API calls |
| `HF_CACHE` | `/home/curtburk/.cache/huggingface` | HuggingFace model cache |

## How It Works

The tool uses a **structured analysis** approach — the LLM never sees raw data rows:

1. **Pandas profiling** generates per-file statistics: schema, descriptive stats, null rates, distributions, correlations
2. **Loss column detection** identifies columns by name (keywords like loss, shrink, damage, variance) and by content (negative values)
3. **Cross-file analysis** computes correlations and aggregated loss summaries
4. **LLM interpretation** receives only the statistical profiles and returns structured JSON with loss drivers, anomalies, patterns, and chart suggestions
5. **Chart generation** materializes the LLM's chart suggestions into Chart.js-ready data from the actual DataFrames

This keeps context windows manageable even with 20+ large files and makes the LLM's task focused and reliable.

## Ports

| Service | Port |
|---------|------|
| App (FastAPI) | 8080 |
| vLLM | 8081 |

## Stack

- **Inference**: vLLM with DFlash speculative decoding (15 draft tokens)
- **Model**: Qwen/Qwen3.6-35B-A3B + z-lab/Qwen3.6-35B-A3B-DFlash
- **Backend**: FastAPI + pandas + Pydantic
- **Frontend**: Vanilla HTML/JS + Chart.js
- **Container**: Docker Compose (python:3.12-slim + nvcr.io/nvidia/vllm:26.01-py3)
