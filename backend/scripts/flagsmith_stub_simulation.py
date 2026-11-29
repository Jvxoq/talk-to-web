"""Fill the Flagsmith experiment with simulated traffic, spending no LLM tokens.

Runs the same `langchain-flagsmith` path the app runs: the wrapped chat model
reads the `system_prompt` flag per user, which sends the exposure, then a vote
goes out as `llm_feedback`. Only the model is a stub. It answers short when the
brief style is in its system prompt and long otherwise, and a simulated user
gives short answers a thumbs up more often.

Run inside the backend container, which has the Flagsmith key in its env:

    docker compose exec backend /app/.venv/bin/python \
        scripts/flagsmith_stub_simulation.py --users 400
"""

# ruff: noqa: S311, T201  # reproducible fake randomness and a CLI's output

import argparse
import random
import secrets
import sys
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_flagsmith import AgentFlags

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from print_system_prompt_variants import BRIEF_STYLE

from app.settings import get_settings

SHORT_ANSWER = "Short answer. " * 10
LONG_ANSWER = "A longer, more detailed answer with background. " * 60
UP_RATE_SHORT = 0.7
UP_RATE_LONG = 0.5
# The client buffers events and drops the oldest when the buffer fills. Each
# user sends about four events, so flushing every 50 users keeps all of them.
FLUSH_EVERY = 50


class StubChatModel(BaseChatModel):
    """Answers by length only: short when the brief style is in the system prompt."""

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(
        self, messages: list[BaseMessage], stop: list[str] | None = None, **_: Any
    ) -> ChatResult:
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        text = SHORT_ANSWER if BRIEF_STYLE in system else LONG_ANSWER
        words = len(text.split())
        usage = {"input_tokens": 50, "output_tokens": words, "total_tokens": 50 + words}
        message = AIMessage(content=text, usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=message)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default=secrets.token_hex(3))
    args = parser.parse_args()

    settings = get_settings()
    flags = AgentFlags(
        settings.flagsmith_environment_key.get_secret_value(),
        api_url=settings.flagsmith_api_url,
        experiments=True,
        auto_metrics=True,
        lkg_path=None,
    )
    if not flags.wait_ready(10):
        sys.exit("Flagsmith did not answer; is it running?")
    model = flags.wrap(StubChatModel())
    rng = random.Random(args.seed)
    counts = {"short": 0, "short_up": 0, "long": 0, "long_up": 0}

    for n in range(1, args.users + 1):
        user_id = f"stub-{args.tag}-{n}"
        reply = model.invoke(
            [SystemMessage(settings.llm_system_prompt), HumanMessage("What is a feature flag?")],
            config={"configurable": {"user_id": user_id}},
        )
        short = reply.content == SHORT_ANSWER
        score = int(rng.random() < (UP_RATE_SHORT if short else UP_RATE_LONG))
        flags.track_feedback(user_id, float(score))
        kind = "short" if short else "long"
        counts[kind] += 1
        counts[f"{kind}_up"] += score
        if n % FLUSH_EVERY == 0:
            flags.flush()

    flags.flush()
    flags.close()
    print(
        f"users={args.users} | short answers: {counts['short_up']}/{counts['short']} up | "
        f"long answers: {counts['long_up']}/{counts['long']} up"
    )
    print("Results are read from Flagsmith's Experiments page, not from this output.")


if __name__ == "__main__":
    main()
