# Flagsmith demo runbook

How to run the Flagsmith integration locally and show it working.
The experiment design and results are in [flagsmith-experiment.md](flagsmith-experiment.md).

## 1. Start Flagsmith

The demo uses a self-hosted Flagsmith on http://localhost:8000.
Any Flagsmith works, including the hosted one. Point `FLAGSMITH_API_URL` at it.

Seed the project, flags, metrics and experiment. Run inside `backend/`:

```bash
FLAGSMITH_ADMIN_PASSWORD=... uv run python scripts/seed_flagsmith.py
```

The seed script is safe to run twice. It creates:

- the project and environment `talk-to-web`;
- the multivariate flag `system_prompt`, with the Deep dive prompt as control and the `brief` variant at 50%;
- the metrics `llm_feedback`, `llm_tokens` and `llm_latency_ms`;
- the running experiment `brief-vs-deep-dive`, with `llm_feedback` as its goal;
- a server-side environment key, written into `backend/.env`.

It saves the admin password in `backend/.env.flagsmith-seed`. Git ignores that file.

Create the `llm_model` flag by hand if you want the model switch: a string flag with the value `smart` or `fast`.

## 2. Run the app

From the repo root:

```bash
cp backend/.env.example backend/.env
```

Fill in the usual keys in `backend/.env`: `DATABASE_URL`, `LLM_API_KEY`, `TAVILY_API_KEY`, `GEMINI_API_KEY`, `DEEPGRAM_API_KEY` and `JWT_SECRET`.
The seed script already added `FLAGSMITH_ENVIRONMENT_KEY` and `FLAGSMITH_API_URL`.
Add the model names the `llm_model` flag may pick:

```text
FLAGSMITH_MODEL_CATALOG={"smart": "deepseek-v4.1-flash", "fast": "glm-5.3-flash"}
```

Flagsmith already uses port 8000, so start the app's backend on 8010:

```bash
BACKEND_PORT=8010 docker compose up --build
```

Open the frontend at http://localhost:5173.

One startup warning is fine: `LFS010 agent_enabled has no flag`. That is the package's optional off switch.

## 3. Show the flags live

1. Sign up and ask a question. Under the answer you see the model that wrote it, the tokens and the time.
2. In Flagsmith, set `llm_model` to `fast`. Ask again. The footer now shows the `fast` model.
   The app refetches flags every 60 seconds (`FLAGSMITH_REFRESH_INTERVAL_SECONDS`), so the change can take up to a minute.
3. Click thumbs up under an answer. That click sends the `llm_feedback` event for your user.

## 4. Fill the experiment

The stub simulation runs the real package path with a fake model. It spends no LLM tokens.
Run it inside the backend container, which already has the Flagsmith key:

```bash
BACKEND_PORT=8010 docker compose exec backend /app/.venv/bin/python scripts/flagsmith_stub_simulation.py --users 400
```

It prints one `LFS016` warning, because the stub has no model catalog. That is fine.

For real answers through the app, use the real simulation instead. It spends tokens and hits the app's rate limits, so keep it small:

```bash
cd backend && uv run python scripts/flagsmith_simulation.py --users 12 --base-url http://localhost:8010
```

## 5. Read the results

Open the experiment in Flagsmith. If the results are empty, click **Refresh**. That runs the jobs that count exposures and compute the results.

Flagsmith needs at least 50 users per variant and 5 conversions before it shows a winner.

## Notes

- Each flag value holds the whole system prompt, tool rules included. If you change the prompt in `backend/app/settings.py`, run `scripts/print_system_prompt_variants.py` and paste the new values.
- Unset `FLAGSMITH_ENVIRONMENT_KEY` and the app runs exactly as before.
