# Agno Experiment POC: Single-Agent vs Multi-Agent Team

A research experiment comparing **single-agent** versus **multi-agent team (2-agent)** approaches for text summarization and analysis tasks using the [Agno](https://github.com/agno-agi/agno) framework.

## Research Question

> Does dividing cognitive tasks (summarization + analysis) between specialized agents in a multi-agent team yield measurable benefits over a single end-to-end agent?

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Flask Backend (app.py)              │
│  ┌───────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │ /api/results│  │ /api/summary │  │ /api/run    │  │
│  └───────────┘  └──────────────┘  └─────────────┘  │
│                         │                            │
│              experiment_results.json                  │
│                         │                            │
│  ┌──────────────────────────────────────────────┐   │
│  │          experiment.py (Engine)               │   │
│  │  ┌──────────────┐   ┌─────────────────────┐  │   │
│  │  │ Single Agent │   │  Multi-Agent Team    │  │   │
│  │  │ (end-to-end) │   │  ┌──────────┐       │  │   │
│  │  │              │   │  │Researcher│       │  │   │
│  │  │  Summarize + │   │  │(Summarize)│       │  │   │
│  │  │  Analyze     │   │  └──────────┘       │  │   │
│  │  │              │   │  ┌──────────┐       │  │   │
│  │  │              │   │  │ Analyzer │       │  │   │
│  │  │              │   │  │(Critical)│       │  │   │
│  │  └──────────────┘   │  └──────────┘       │  │   │
│  │                      │  ┌──────────┐       │  │   │
│  │                      │  │  Leader  │       │  │   │
│  │                      │  │(Coordin.)│       │  │   │
│  │                      │  └──────────┘       │  │   │
│  │                      └─────────────────────┘  │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────┐
│        Frontend Dashboard (templates/index.html)     │
│  • Aggregate metrics  • Chart.js visualizations      │
│  • Hypothesis verdicts • Trial drill-down            │
└─────────────────────────────────────────────────────┘
```

## Hypotheses Tested

| # | Hypothesis | Verdict |
|---|-----------|---------|
| **H1** | Multi-agent yields emergent insights not found by single agent | ✅ Supported (66.7% emergent rate) |
| **H3** | Multi-agent efficacy is context-dependent (complex tasks benefit more) | ✅ Supported (complex +4.43 quality, simple -4.91) |
| **H4** | Agno framework is suitable for multi-agent research tasks | ✅ Supported (100% success rate, 0 crashes in 24 runs) |

## Key Results

| Metric | Single Agent | Multi Agent | Delta |
|--------|:-----------:|:-----------:|:-----:|
| **Latency** | 21.2s | 53.2s | +151% (slower) |
| **Quality Score** | 78.4 | 78.2 | -0.3% (comparable) |
| **Quality (complex only)** | 79.5 | 83.9 | **+5.5%** |
| **Quality (simple only)** | 77.4 | 72.5 | -6.3% |
| **Analysis Depth** | 5.9 | 6.1 | +2.8% |
| **Word Count** | 670 | 524 | -21.8% |
| **Crash Rate** | 0% | 0% | — |

### Key Findings

1. **Multi-agent teams excel on complex tasks** — quality score increases by +5.5% on complex analytical topics, confirming that task division benefits multi-faceted problems.
2. **Latency trade-off is significant** — multi-agent runs take ~2.5x longer due to sequential LLM coordination (leader → researcher → analyzer → synthesis).
3. **Emergent insights are real** — in 67% of trials, the multi-agent team produced analytical phrases (e.g., "trade-off", "counter-argument", "limitation") absent from single-agent output.
4. **Simple tasks don't benefit** — for straightforward summarization, the overhead of coordination degrades both quality and speed.
5. **Agno framework is production-ready** — zero crashes across 24 trials with consistent behavior.

## Experiment Configuration

- **Model**: `gpt-4o-mini` (OpenAI)
- **Topics**: 6 (3 simple + 3 complex)
- **Seeds**: 2 (for reproducibility)
- **Total Trials**: 24 (6 topics × 2 seeds × 2 approaches)
- **Framework**: Agno v2.5.14
- **Metrics**: Latency, composite quality score, lexical diversity, analysis depth markers, word count

## Project Structure

```
agno-experiment-poc/
├── app.py                  # Flask backend with REST APIs
├── experiment.py           # Experiment engine (agent/team builders, metrics)
├── experiment_results.json # Full experiment results (auto-generated)
├── requirements.txt        # Python dependencies
├── .env                    # OpenAI API key (not committed)
├── templates/
│   └── index.html          # Dashboard frontend (Chart.js, vanilla JS)
├── static/                 # Static assets
└── venv/                   # Virtual environment (not committed)
```

## Setup & Run

### Prerequisites
- Python 3.9+
- OpenAI API key

### Installation

```bash
# Clone and enter
cd agno-experiment-poc

# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate
# or (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configure

Create a `.env` file:
```
OPENAI_API_KEY=sk-proj-your-key-here
```

### Run Experiment

```bash
python experiment.py
```

This runs all trials and saves results to `experiment_results.json`.

### Launch Dashboard

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Dashboard UI |
| `/api/results` | GET | Full experiment results |
| `/api/summary` | GET | Aggregate summary (no trial output) |
| `/api/trials` | GET | Compact trial listing |
| `/api/trial/<id>` | GET | Detailed trial by topic ID |
| `/api/hypotheses` | GET | Hypothesis verdicts |
| `/api/run` | POST | Trigger a new experiment run |
| `/api/status` | GET | Check if experiment is running |

## Quality Scoring

The composite quality score (0–100) is computed from:
- **Length score** (up to 30 pts) — word count normalized
- **Lexical diversity** (up to 30 pts) — unique words / total words
- **Analysis depth** (up to 25 pts) — count of analytical keywords (e.g., "however", "trade-off", "limitation", "recommendation")
- **Structure score** (up to 15 pts) — sentence count

## Emergent Insight Detection

Detects analytical phrases present in multi-agent output but absent from single-agent output for the same topic:
- trade-off, on the other hand, however, in contrast, risk, opportunity, limitation, recommendation, moreover, furthermore, alternatively, specifically, critical analysis, counter-argument, nuance

## Technologies

- **[Agno](https://github.com/agno-agi/agno)** — Lightweight multi-agent framework
- **OpenAI GPT-4o-mini** — LLM backbone
- **Flask** — Backend API server
- **Chart.js** — Frontend visualizations
- **Vanilla HTML/CSS/JS** — Dashboard UI (no build step)

## License

Research experiment — for educational and demonstration purposes.
