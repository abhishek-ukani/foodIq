# FoodIQ — AI-Native Food Ordering Intelligence Platform
### A Portfolio Project Plan for AI Engineer Transition

**Built on:** builder-hub (Django backend) + builder-hub-react, with 200k+ orders / 6 years of synthetic data

---

## Project Goal

Build a single, integrated AI system on top of your existing food-ordering platform that demonstrates: semantic search & RAG, recommendation systems with proper evaluation, time-series forecasting, multi-agent orchestration, MCP tool exposure, and workflow automation (n8n). The end state is not a notebook — it's a running service with an API, an agent layer, and a chatbot UI you can demo live in an interview.

**Target outcome for resume/portfolio:**
> "Designed and built a multi-agent AI platform for a food-ordering business, combining RAG-based semantic search, a hybrid recommendation engine (evaluated via precision@k/recall@k), Prophet-based demand forecasting, and a LangGraph multi-agent router — all exposed via a custom MCP server and integrated into n8n automation workflows. Served via FastAPI with an evaluation harness for regression testing of agent and retrieval quality."

---

## Architecture Overview

```
                         ┌─────────────────────┐
                         │   React Chat UI      │
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │   FastAPI Gateway     │
                         └──────────┬───────────┘
                                    │
                    ┌───────────────▼────────────────┐
                    │   Supervisor Agent (LangGraph)  │
                    └─┬──────┬──────┬──────┬──────────┘
                      │      │      │      │
              ┌───────▼─┐ ┌──▼───┐ ┌▼─────┐ ┌▼──────────┐
              │ Support │ │ Reco │ │ Ops/ │ │ Analytics  │
              │ Agent   │ │Agent │ │Forec.│ │ (NL→SQL)   │
              └───┬─────┘ └──┬───┘ └──┬───┘ └──┬─────────┘
                  │          │        │        │
            ┌─────▼──────────▼────────▼────────▼─────┐
            │     MCP Server (tool definitions)        │
            └─────┬─────────────────────────┬──────────┘
                  │                         │
         ┌────────▼────────┐      ┌─────────▼─────────┐
         │ Postgres+pgvector│      │ Prophet/Forecast  │
         │ (orders, embeds) │      │ models             │
         └──────────────────┘      └────────────────────┘
                  │
         ┌────────▼────────┐
         │  n8n workflows   │
         │ (scheduled/event)│
         └──────────────────┘
```

---

## Milestone 0 — Foundations & Data Prep
**Duration: 3–4 days**

Goal: Get your existing 200k+ order dataset into a shape every later milestone can build on without rework.

Tasks:
- Audit your builder-hub schema (Thali, MealSlot, Ratings, WishlistItem, Inventory, Delivery) and document it as an ERD.
- Write a data quality pass with pandas: nulls, duplicate orders, outlier order values, missing ratings.
- Create a clean, denormalized "analytics view" (a materialized view or a separate read-optimized table) joining orders + items + ratings + user — this will be reused by the recommender, forecaster, and analytics agent.
- Set up a dedicated `ml` schema in Postgres to keep AI artifacts (embeddings, model metadata) separate from transactional tables.

Deliverables:
- ERD diagram
- `analytics_view` table/materialized view
- Data quality report (markdown or notebook, kept out of the final portfolio repo — this is internal)

Resume line: *"Designed a denormalized analytics layer over a 200k+ row transactional dataset to support downstream ML pipelines."*

---

## Milestone 1 — Embeddings & Semantic Search (RAG Foundation)
**Duration: 1 week**

Goal: Every item, thali, and order description becomes a vector. This underpins RAG, the chatbot, and the recommender's content-based half.

Tasks:
- Install and configure `pgvector` extension on your Postgres instance.
- Generate embeddings for: menu items, thali descriptions, and a synthetic "order summary" text per order (e.g., "2x Paneer Thali, medium spice, evening delivery") using `sentence-transformers` (`all-MiniLM-L6-v2`).
- Build an ingestion pipeline (Python script, idempotent, batched) that embeds and upserts into pgvector — this becomes the basis of your n8n "embed new orders" workflow later.
- Build a retrieval function: given a natural-language query, return top-k semantically similar menu items/orders with cosine similarity scores.
- Write a small eval set (20–30 hand-labeled query→expected-item pairs) and measure retrieval precision@5.

Deliverables:
- `embedding_pipeline.py`
- `retriever.py` with a clean function signature (`search(query: str, k: int) -> List[Result]`)
- Retrieval eval report (precision@5 on your labeled set)

Resume line: *"Built a pgvector-based semantic retrieval pipeline over 200k+ records, achieving [X]% precision@5 on a hand-labeled evaluation set."*

---

## Milestone 2 — Hybrid Recommendation Engine
**Duration: 1–1.5 weeks**

Goal: This is your most "classic ML" piece — make sure it's rigorous, not just a cosine-similarity demo.

Tasks:
- Build the user-item interaction matrix from your 6-year order history.
- Implement collaborative filtering (matrix factorization — implicit ALS or surprise library — works well with implicit signals like order counts/ratings).
- Implement content-based scoring using the Milestone 1 embeddings (user's historical item embeddings averaged → similarity to candidate items).
- Combine into a hybrid scorer (weighted blend or a simple learned re-ranker).
- **Evaluation is the differentiator here:** train/test split by time (not random — use the last month as holdout, since this is realistic for a food business), compute precision@k, recall@k, and coverage. Compare hybrid vs. CF-only vs. content-only in a small report/table.
- Expose as a FastAPI endpoint: `GET /recommendations/{user_id}`.

Deliverables:
- `recommender.py` (CF + content + hybrid blend)
- Evaluation notebook/report with comparison table and a short write-up of findings
- FastAPI endpoint, live

Resume line: *"Built and evaluated a hybrid recommendation engine (collaborative filtering + embedding-based content scoring), improving precision@10 by [X]% over collaborative-only baseline using time-based holdout evaluation."*

---

## Milestone 3 — Demand Forecasting
**Duration: 1 week**

Goal: A second, independently useful ML artifact — and the basis of your "ops agent."

Tasks:
- Aggregate historical orders into daily/weekly per-item demand series.
- Build baseline (naive/seasonal-naive) and Prophet/statsmodels (SARIMA) forecasts.
- Backtest with rolling-origin cross-validation — report MAPE/MAE per model, justify your final choice.
- Wrap as a function: `forecast_demand(item_id, horizon_days) -> List[(date, predicted_qty)]`.
- Expose as a FastAPI endpoint.

Deliverables:
- `forecasting.py`
- Backtest report comparing models
- FastAPI endpoint

Resume line: *"Implemented and backtested demand forecasting models (Prophet, SARIMA) over multi-year order data, reducing forecast error by [X]% vs. naive baseline."*

---

## Milestone 4 — MCP Server
**Duration: 4–5 days**

Goal: Expose Milestones 1–3 as MCP tools so any MCP-compatible agent (including Claude) can call your platform directly. This is the single most differentiating piece of the project right now.

Tasks:
- Define MCP tool schemas: `search_menu`, `get_recommendations`, `get_forecast`, `get_order_status`, `get_user_history`.
- Implement the MCP server (Python MCP SDK) wrapping your existing FastAPI services — don't duplicate logic, just adapt the interface.
- Test against an MCP client (Claude Desktop or your own LangGraph agent) to confirm tool-calling works end to end.
- Document the tool schemas clearly (this doubles as your README's most impressive section).

Deliverables:
- `mcp_server.py`
- Tool schema docs
- A short demo video/gif of Claude Desktop calling your tools live

Resume line: *"Built a custom MCP server exposing recommendation, forecasting, and search capabilities as agent-callable tools, enabling integration with any MCP-compatible LLM client."*

---

## Milestone 5 — Multi-Agent System (LangGraph)
**Duration: 1.5–2 weeks**

Goal: The orchestration layer. This is where you prove you can build *agentic* systems, not just call an LLM with tools bolted on.

Tasks:
- **Supervisor agent:** classifies incoming user/staff queries and routes to the right specialist agent.
- **Support/chatbot agent:** the user-facing assistant (full detail in Milestone 6).
- **Recommendation agent:** wraps Milestone 2, can explain *why* it recommended something using retrieved context.
- **Ops/forecasting agent:** answers kitchen-staff queries ("how much paneer for tomorrow") using Milestone 3.
- **Analytics agent (NL-to-SQL):** translates natural language questions into SQL against your `analytics_view`, executes safely (read-only DB role, query validation), and returns a formatted answer. This is a great showcase piece on its own.
- Add conversation memory (per-session state) so agents don't lose context across turns.
- Add basic guardrails: reject destructive SQL, rate-limit tool calls, fallback responses when a tool fails.

Deliverables:
- `agents/` module with supervisor + 4 specialist agents
- Routing eval set: 20–30 sample queries with expected-agent labels, measure routing accuracy
- A few recorded example conversations showing multi-turn, multi-agent handling

Resume line: *"Designed a LangGraph-based multi-agent system with a supervisor router directing queries across four specialized agents (support, recommendations, forecasting, NL-to-SQL analytics), with guardrails for safe SQL execution."*

---

## Milestone 6 — Personalized Chatbot (Support Agent Deep-Dive)
**Duration: 1 week** *(can run partly parallel with Milestone 5)*

Goal: The demo centerpiece — a chatbot that clearly knows who it's talking to.

Tasks:
- Tool-calling agent with: `get_user_order_history`, `get_user_preferences_summary` (derived from ratings + order patterns), `get_order_status`, `search_menu_semantic`, `get_recommendations_for_user`.
- Prompt engineering to make the agent decide *which* tools to call based on intent — test against ambiguous queries ("what should I get today" vs. "where's my order").
- Add a lightweight user-preference summarizer: a scheduled job (or on-demand LLM call) that condenses a user's last N orders + ratings into a short natural-language profile ("prefers mild spice, orders paneer thalis frequently, rarely orders on weekends") — cache this so it's not regenerated every message.
- Build the chat UI in your existing React frontend (or a simple standalone React/Streamlit interface if faster).

Deliverables:
- `support_agent.py`
- Working chat UI with at least 3 recorded demo conversations (status check, recommendation request, general question)

Resume line: *"Built a personalized conversational assistant that dynamically retrieves user-specific order history and preference profiles to ground LLM responses, reducing irrelevant recommendations through tool-grounded context."*

---

## Milestone 7 — n8n Automation Layer
**Duration: 3–4 days**

Goal: Show you understand where LLM agents fit *into* a business process, not just inside a chat window.

Tasks:
- **Workflow A (scheduled):** nightly job calls the forecasting agent/MCP tool, generates a kitchen-prep summary, sends to Slack/email.
- **Workflow B (event-triggered):** webhook fires on new order → triggers incremental embedding update (calls your Milestone 1 ingestion pipeline) → checks inventory thresholds → alerts if low stock.
- **Workflow C (scheduled):** weekly personalized recommendation digest — calls the recommendation agent per active user, sends a notification.
- Document each workflow with a screenshot of the n8n canvas.

Deliverables:
- n8n workflow exports (JSON) in the repo
- Screenshots/diagrams of each workflow
- Short write-up of the business logic each automates

Resume line: *"Integrated AI agents into business workflows via n8n, automating daily ops reporting, inventory alerting, and personalized notification campaigns."*

---

## Milestone 8 — Serving, Evaluation Harness & Polish
**Duration: 1 week**

Goal: The difference between "project that works on my machine" and "project I'd trust in production" — this is what senior interviewers actually probe.

Tasks:
- Consolidate all services behind FastAPI with consistent error handling and logging.
- Build a lightweight eval harness: a JSON/YAML file of test cases (retrieval queries, agent routing cases, recommendation sanity checks) that runs as a script — effectively regression tests for AI quality, not just code correctness.
- Add basic latency logging per endpoint/tool call.
- Write the README: architecture diagram, setup instructions, demo gif/video, eval results table, "what I'd do with more time" section (shows maturity).
- Optional but valuable: deploy a minimal version (Railway/Render/AWS free tier) so it's link-shareable, not just a repo.

Deliverables:
- `eval_harness/` with runnable regression tests
- Polished README with architecture diagram and results
- (Optional) live deployed demo link

Resume line: *"Built an evaluation harness for regression-testing retrieval and agent quality, with latency monitoring across all AI service endpoints."*

---

## Suggested Build Order & Timeline

| Phase | Milestones | Approx. Duration |
|---|---|---|
| 1 | M0 — Data foundations | 3–4 days |
| 2 | M1 — Embeddings/RAG | 1 week |
| 3 | M2 — Hybrid recommender | 1–1.5 weeks |
| 4 | M3 — Forecasting | 1 week |
| 5 | M4 — MCP server | 4–5 days |
| 6 | M5 + M6 — Multi-agent + chatbot (parallel) | 2–2.5 weeks |
| 7 | M7 — n8n automation | 3–4 days |
| 8 | M8 — Eval harness, polish, deploy | 1 week |

**Total: roughly 8–10 weeks at a steady, part-time pace.** You can start interviewing/applying once M0–M4 are solid (you'll already have a strong RAG + recommender + MCP story), and use M5–M8 as "currently building" talking points that show momentum.

---

## A Note on Sequencing

Don't try to parallelize too early — M1 (embeddings) is a dependency for M2 (recommender's content half), M4 (MCP), and M6 (chatbot's semantic search tool). Get it solid and well-tested before branching out. Everything from M5 onward depends on M1–M4 being stable, callable functions/endpoints, not notebooks — so resist the urge to leave things as exploratory scripts once a milestone is "working."

---

## Next Steps

When you're ready to start, the most useful thing you can share is your actual builder-hub schema (models.py or a DB dump of table structures) so Milestone 0 and 1 can be scaffolded against your real columns instead of placeholders.
