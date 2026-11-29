"""Generate simulated traffic for the Flagsmith demo.

Each simulated user signs up, asks a few questions and votes on each answer.
Flagsmith picks the system-prompt variant. This script only decides how a
simulated user reacts; results come from Flagsmith's Experiments page.

It spends REAL LLM tokens and hits the app's rate limits, so keep the defaults
small. Run from `backend/`:

    uv run python scripts/flagsmith_simulation.py --users 12
"""

# ruff: noqa: S311, T201  # reproducible fake randomness and a CLI's output

import argparse
import json
import random
import secrets
import time
from dataclasses import dataclass

import httpx

QUESTIONS: tuple[str, ...] = (
    "What is feature flagging?",
    "How does a Docker healthcheck work?",
    "What is a server-sent event?",
    "How does a feature flag A/B test pick a variant?",
    "What is a Postgres connection pool?",
    "Why do LLMs need a system prompt?",
)
PASSWORD = "Sim!Pass9x7-demo"  # noqa: S105
SHORT_ANSWER_WORDS = 120
RATE_LIMIT_SLEEP_SECONDS = 65


@dataclass(frozen=True)
class Reply:
    """The text a user saw and whether the stream finished cleanly."""

    text: str
    ok: bool


def parse_args() -> argparse.Namespace:
    """Read the CLI options and check the question count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--users", type=int, default=12)
    parser.add_argument("--questions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default=secrets.token_hex(3))
    args = parser.parse_args()
    if not 1 <= args.questions <= 3:
        parser.error("--questions must be between 1 and 3 (rate limits)")
    return args


def register(client: httpx.Client, email: str) -> str:
    """Create one simulated account and return its access token."""
    response = client.post("/auth/register", json={"email": email, "password": PASSWORD})
    response.raise_for_status()
    token: str = response.json()["access_token"]
    return token


def start_conversation(client: httpx.Client, headers: dict[str, str], model: str, n: int) -> int:
    """Open one thread for the simulated user."""
    response = client.post(
        "/conversations/",
        headers=headers,
        json={"title": f"Flagsmith demo {n}", "model_type": model},
    )
    response.raise_for_status()
    conversation_id: int = response.json()["id"]
    return conversation_id


def read_stream(response: httpx.Response) -> Reply:
    """Accumulate `delta` frames until `done`; an `error` frame fails the answer."""
    parts: list[str] = []
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        try:
            frame = json.loads(line.removeprefix("data:").strip())
        except ValueError:
            # One token's worth of text in a frame we cannot read. Dropping
            # it beats losing the whole answer, the way the frontend does.
            continue
        if "delta" in frame:
            parts.append(frame["delta"])
        elif "error" in frame:
            print(f"stream error: {frame['error']}")
            return Reply(text="", ok=False)
        elif frame.get("done") is True:
            return Reply(text="".join(parts), ok=True)
    print("stream ended without a done frame")
    return Reply(text="", ok=False)


def ask(client: httpx.Client, headers: dict[str, str], payload: dict[str, object]) -> Reply:
    """Send one chat request, retrying once after a 429."""
    for attempt in range(2):
        try:
            with client.stream(
                "POST", "/generate/text/", headers=headers, json=payload
            ) as response:
                if response.status_code == 429:
                    if attempt == 1:
                        print("rate limited again, skipping this question")
                        return Reply(text="", ok=False)
                    print("rate limited, sleeping 65s")
                    time.sleep(RATE_LIMIT_SLEEP_SECONDS)
                    continue
                response.raise_for_status()
                return read_stream(response)
        except httpx.HTTPError as exc:
            print(f"HTTP error on /generate/text/: {exc}")
            return Reply(text="", ok=False)
    return Reply(text="", ok=False)


def send_feedback(client: httpx.Client, headers: dict[str, str], cid: int, score: int) -> None:
    """Send the simulated reaction. A non-204 is reported and ignored."""
    response = client.post(
        "/feedback/", headers=headers, json={"conversation_id": cid, "score": score}
    )
    if response.status_code != 204:
        print(f"feedback failed: {response.status_code} {response.text[:200]}")


def vote(rng: random.Random, word_count: int) -> int:
    """Pick the reaction without knowing the variant: short answers get 0.7."""
    probability = 0.7 if word_count <= SHORT_ANSWER_WORDS else 0.5
    return int(rng.random() < probability)


def main() -> None:
    """Run all simulated users and print one line per answer plus a summary."""
    args = parse_args()
    counts = {"answers": 0, "ups": 0, "short": 0, "short_up": 0, "long": 0, "long_up": 0}

    with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
        models = client.get("/models/")
        models.raise_for_status()
        model: str = models.json()["default"]
        print(f"model={model} users={args.users} questions={args.questions} tag={args.tag}")
        for user_index in range(args.users):
            number = user_index + 1
            email = f"sim-{args.tag}-{number}@example.com"
            try:
                token = register(client, email)
            except httpx.HTTPError as exc:
                print(f"registration failed for {email}: {exc}")
                continue
            headers = {"Authorization": f"Bearer {token}"}
            try:
                conversation_id = start_conversation(client, headers, model, number)
            except httpx.HTTPError as exc:
                print(f"conversation failed for {email}: {exc}")
                continue

            for question_index in range(args.questions):
                delivered = QUESTIONS[(user_index + question_index) % len(QUESTIONS)]
                stub = " ".join(delivered.split()[:5])
                payload: dict[str, object] = {
                    "model": model,
                    "user_input": delivered,
                    "temperature": 0,
                    "conversation_id": conversation_id,
                }
                reply = ask(client, headers, payload)
                if not reply.ok:
                    continue

                words = len(reply.text.split())
                rng = random.Random(args.seed * 1009 + user_index * 17 + question_index)
                score = vote(rng, words)
                counts["answers"] += 1
                counts["ups"] += score
                if words <= SHORT_ANSWER_WORDS:
                    counts["short"] += 1
                    counts["short_up"] += score
                else:
                    counts["long"] += 1
                    counts["long_up"] += score
                print(f"user {number} | {stub} | words={words} | vote={'up' if score else 'down'}")
                send_feedback(client, headers, conversation_id, score)

    short_rate = counts["short_up"] / counts["short"] if counts["short"] else 0.0
    long_rate = counts["long_up"] / counts["long"] if counts["long"] else 0.0
    print(
        f"answers={counts['answers']} thumbs_up={counts['ups']} | "
        f"short up-rate={short_rate:.2f} ({counts['short_up']}/{counts['short']}) | "
        f"long up-rate={long_rate:.2f} ({counts['long_up']}/{counts['long']})"
    )
    print("Results are read from Flagsmith's Experiments page, not from this output.")


if __name__ == "__main__":
    main()
