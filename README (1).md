# 🧠 Autonomous Data Intelligence Agent

An autonomous agent that takes **any dataset** and produces a complete analysis report — no human intervention needed. Built with LangGraph + LangChain + Groq (Llama 4 Maverick).

```
load_data → clean_data → schema + questions → dtype optimization
         → batched Q&A → visualizations → executive report → export
```

![Pipeline](https://img.shields.io/badge/LLM_Calls-3_total-green) ![Provider](https://img.shields.io/badge/Provider-Groq_(free)-blue) ![Python](https://img.shields.io/badge/Python-3.10+-yellow)

---

## What It Does

| Step | Method | LLM Calls |
|------|--------|-----------|
| **Load data** | HuggingFace / CSV / Parquet / Excel | 0 |
| **Clean data** | Auto-detect NaNs → median fill (numeric), mode fill (categorical), drop sparse columns | 0 |
| **Profile + Questions** | LLM generates domain context, dataset profile, and analytical questions in 1 call | 1 |
| **Dtype optimization** | Rule-based: float64→32, int64→32, object→category | 0 |
| **Answer questions** | All questions batched into 1 LLM call with computed statistics | 1 |
| **Visualizations** | Matplotlib: missing values, distributions, correlations heatmap | 0 |
| **Executive report** | LLM synthesizes findings + cleaning report into summary | 1 |
| **Export** | Full markdown report with all sections | 0 |

**3 LLM calls total** — designed for free-tier API limits.

---

## Sample Output

The agent produces:
- **Data Cleaning Report** — every NaN fix documented with action and rationale
- **Dataset Profile** — purpose, key variables, quality notes, early patterns
- **Analytical Q&A** — 3-5 questions with answers, key metrics, and implications
- **Visual Dashboard** — missing values, distributions, correlation heatmap
- **Executive Summary** — findings, recommendations, modelling opportunities

---

## Quick Start

### 1. Get a Free Groq API Key

1. Go to [console.groq.com](https://console.groq.com) → Sign up (no credit card)
2. Left sidebar → **API Keys** → **Create API Key**
3. Copy the key

### 2. Set Up

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/data-intelligence-agent.git
cd data-intelligence-agent

# Install dependencies
pip install langchain langchain-groq langgraph datasets pandas matplotlib seaborn pyarrow

# Set your API key
export GROQ_API_KEY="gsk_your_key_here"
```

### 3. Run

**Option A — Jupyter / Colab:**
Open `data_intelligence_agent.ipynb` and run all cells.

For Colab, use the secrets manager (🔑 icon) to add `GROQ_API_KEY`.

**Option B — Switch datasets:**
Edit the `DATA_SOURCE` line in the notebook:

```python
# HuggingFace dataset
DATA_SOURCE = make_source("huggingface", "maharshipandya/spotify-tracks-dataset")

# Local CSV
DATA_SOURCE = make_source("file", "data/sales.csv")

# Local Parquet
DATA_SOURCE = make_source("file", "data/transactions.parquet")
```

---

## Architecture

```
┌───────────┐    ┌────────────┐    ┌──────────────────────────┐    ┌───────────────┐
│ load_data │───▶│ clean_data │───▶│ extract_schema_questions │───▶│ convert_dtypes│
│  (0 LLM)  │    │  (0 LLM)   │    │       (1 LLM call)       │    │   (0 LLM)     │
└───────────┘    └────────────┘    └──────────────────────────┘    └───────┬───────┘
                                                                          │
┌──────────┐    ┌─────────────────┐    ┌───────────────┐                  │
│  export  │◀───│ generate_report │◀───│gen_visuals    │◀───────────────── │
│ (0 LLM)  │    │   (1 LLM call)  │    │  (0 LLM)     │    ┌─────────────┴──────┐
└──────────┘    └─────────────────┘    └───────────────┘◀───│ answer_all_questions│
                                                            │   (1 LLM call)     │
                                                            └────────────────────┘
```

Built with **LangGraph** (stateful graph orchestration) on top of **LangChain** (LLM abstraction).

### NaN Cleaning Rules

| Condition | Action |
|-----------|--------|
| Column > 60% null | Drop column |
| Numeric null | Fill with median |
| Categorical (low cardinality) null | Fill with mode |
| Categorical (high cardinality) null | Fill with `"Unknown"` |
| Boolean null | Fill with `False` |
| Datetime null | Forward fill |
| Duplicate rows | Drop |

### State Serialization

All state is msgpack-serializable for LangGraph checkpointing:
- DataFrames → saved as Parquet temp files, paths stored in state
- DataSource → plain `dict` (not dataclass)
- Metadata → numpy types converted to Python natives via `to_native()`

---

## Swap LLM Providers

The agent works with any LangChain-compatible provider:

```python
# Groq — free, 1000 requests/day (default)
from langchain_groq import ChatGroq
llm = ChatGroq(model="meta-llama/llama-4-maverick-17b-128e-instruct")

# OpenAI — pay-per-use, ~$0.001 per run
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")

# Google Gemini — free but limited (250 req/day)
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
```

---

## Lessons Learned

This agent went through 3 major iterations. Key takeaways:

1. **Provider limits > framework optimization** — No code trick fixes a depleted API quota. Switching from Gemini free tier to Groq solved everything instantly.
2. **Batch LLM calls aggressively** — Went from 6 separate calls to 3 batched calls with no quality loss.
3. **State serialization is a design concern** — Dataclasses, DataFrames, and numpy types all break LangGraph's msgpack serializer. Design for it upfront.
4. **Rule-based > LLM for deterministic tasks** — NaN cleaning, dtype optimization, and visualization don't need an LLM.
5. **Cache everything** — Hash-based response cache means re-running costs 0 API calls.

Full journey documentation: [`JOURNEY.md`](JOURNEY.md)

---

## Project Structure

```
├── data_intelligence_agent.ipynb   # Main notebook (run this)
├── JOURNEY.md                      # Full development journey & lessons learned
├── README.md                       # This file
└── sample_output/                  # Example reports (optional)
    ├── data_report_spotify.md
    └── visuals.png
```

---

## Tech Stack

- **[LangGraph](https://github.com/langchain-ai/langgraph)** — Stateful graph orchestration for multi-step agents
- **[LangChain](https://github.com/langchain-ai/langchain)** — LLM abstraction (prompts, chains, provider switching)
- **[Groq](https://groq.com)** — Fast, free inference (Llama 4 Maverick)
- **Pandas / NumPy** — Data processing and statistics
- **Matplotlib / Seaborn** — Automated visualizations

---

## License

MIT

---

*Built by [Amr Mosallem](https://www.linkedin.com/in/YOUR_LINKEDIN/) — Data Scientist at Banque Misr*
