# Flagsmith integration: the answer-style experiment

**Which answer style makes users happier: Brief or Deep dive?**

talk-to-web answers questions with web search and the user's own documents.
We test two answer styles behind one Flagsmith flag. A thumbs-up on an answer counts as "satisfied".
The app reads flags through [`langchain-flagsmith`](https://pypi.org/project/langchain-flagsmith/), the package we built for this hackathon.

## Result

**Brief wins.** Flagsmith gives Brief a better than 99.9% chance to beat Deep dive.

| Variant | Users | Thumbs up | Thumbs-up rate |
|---|---|---|---|
| Deep dive (control) | 181 | 85 | 47% |
| Brief | 219 | 158 | 72% |

Brief lifts the thumbs-up rate by 54% over the control.

## Design

| Question | Answer |
|---|---|
| Hypothesis | People use a web-search chat to get an answer fast. The Brief style earns more thumbs-up than Deep dive. |
| Variants | One multivariate flag, `system_prompt`. The control value is the Deep dive prompt. The `brief` variant holds the Brief prompt. |
| Split | 50% of users get `brief`. The rest get the control. Flagsmith splits by user id, so one user always sees the same style. |
| Metric | Thumbs-up rate, from the `llm_feedback` event (1 = up, 0 = down). Each answer also sends an exposure event, plus `llm_tokens` and `llm_latency_ms`. |
| Traffic | Simulated: 400 users, one question each. See [How the traffic was made](#how-the-traffic-was-made). |

## The two prompts

Both prompts keep the app's own system prompt, with its tool rules for `retrieve_documents`, `search_web` and `fetch_web_pages`.
The flag value replaces the whole system message, so each value is **the app's prompt + one style block**.

**Brief** style block:

> Give the answer first, in at most 3 bullet points. Keep the whole reply under 120 words.
> Put sources as a short list at the end. No intro, no recap.

**Deep dive** style block:

> Explain the answer fully, with short sections and the source named next to each claim.
> End with one suggested follow-up question the user could ask next.

`backend/scripts/print_system_prompt_variants.py` prints both full values, ready to paste into Flagsmith.

## How the traffic was made

`backend/scripts/flagsmith_stub_simulation.py` runs the same package path the app runs, with a stub model in place of the LLM.

1. Each simulated user calls the wrapped model with their own user id.
2. The wrapper reads `system_prompt` for that user and sends the exposure event. Flagsmith picks the variant, not the script.
3. The stub answers short when it sees the Brief block in its prompt, and long otherwise.
4. The script votes: short answers get a thumbs-up 70% of the time, long ones 50%. It sends the vote as `llm_feedback`.

So the reaction rates are made up, and the experiment pipeline is real.
It spends no LLM tokens.
Flagsmith counted all 400 users. The split landed at 219 and 181 because Flagsmith assigns each user by a hash of their id, not by taking turns.

`backend/scripts/flagsmith_simulation.py` does the same with real answers through the running app. It signs up users, asks real questions and clicks the thumbs buttons. It spends real tokens, so we used it for a small check only: 24 answers, short ones got 9 of 12 thumbs up, long ones 5 of 12.

## How it fits in the app

- **One client.** `backend/app/adapters/feature_flags/flagsmith_flags.py` builds one `AgentFlags` client. `backend/app/composition.py` wires it in. It is the only module that imports the package.
- **The model.** `flags.wrap(model)` reads the flags for the logged-in user on every call. Only the answering model is wrapped. The summarizer keeps its own prompts, so the answer style never leaks into summaries.
- **Model switch.** The `llm_model` flag picks a model by name, `fast` or `smart`. `FLAGSMITH_MODEL_CATALOG` maps each name to a real model. Each answer shows the model that wrote it, so a flag flip shows up on the next reply.
- **Feedback.** Thumbs buttons under each answer call `POST /feedback/`. The route sends `llm_feedback` for that user.
- **User id.** The logged-in user's opaque id. Never an email.
- **Off switch.** Leave `FLAGSMITH_ENVIRONMENT_KEY` unset and a no-op client takes its place. The app then runs exactly as before.
- **Outage safe.** If Flagsmith is down, every flag falls back to its default. A reply never fails because of Flagsmith.

How to run all of this locally: [flagsmith-demo.md](flagsmith-demo.md).
