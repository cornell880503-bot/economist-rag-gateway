# The Economist · Authority-First RAG Gateway

A prototype demonstrating how The Economist can protect and monetise premium journalism in the age of AI agents.

## Core Concept

Instead of letting AI agents freely scrape content, The Economist becomes the **authoritative licensed data source** that agents must go through — on Economist's terms.

```
User Query → RAG Gateway → Economist Knowledge Base
                ↓
        MCP Protocol Response
        (attribution + access tier + guardrails enforced)
                ↓
        Third-party AI Agent (GPT / Claude / Apple Intelligence)
```

## Features

- **RAG Engine** — TF-IDF retrieval over 15 Economist articles across 5 topic clusters
- **Multi-Agent Access Tiers** — GPT-4o, Claude, Apple Intelligence, and Unlicensed Bot each receive differentiated access via MCP protocol
- **Grounding Visualisation** — Every sentence in the answer is colour-coded to its source article
- **Dynamic Paywall** — Queries containing forecast/data/strategy trigger subscriber-only gate
- **Editorial Guardrail Panel** — 6-point automated fact-check and policy audit on every response
- **MCP Protocol View** — Live JSON payload sent to requesting agent, with attribution, watermark, and commercial-use controls enforced

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Demo Scenarios

| Query | Agent | What to show |
|-------|-------|-------------|
| `AI regulation in Europe` | GPT-4o | Full response with grounding colours |
| `Singapore economic strategy` | Apple Intelligence | Summary-only tier |
| `global debt forecast` | Claude | Paywall triggered |
| `any query` | Unlicensed Bot | Full access denial + red MCP payload |

## Tech Stack

- **Streamlit** — UI framework
- **scikit-learn TF-IDF** — Retrieval engine (production: embedding + vector DB)
- **MCP Protocol** — Simulated Model Context Protocol for agent-to-content attribution

## Pitch

> *Search engines indexed us for free. We won't let AI agents do the same.*

This prototype demonstrates The Economist's RAG Gateway as a licensable API product — turning the content archive into AI-era infrastructure rather than a victim of it.

---

*Prototype built for The Economist Gen AI Team. Article content is illustrative; links point to real Economist section pages.*
