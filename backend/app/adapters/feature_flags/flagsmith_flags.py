"""Feature-flag adapters.

`FlagsmithFlags` wraps the `langchain-flagsmith` package; `NullFlags` is the
no-op twin wired in when no environment key is configured. Both expose the same
methods, so composition never branches on which one it holds - the same shape
as `LangfuseTracer` / `NullTracer`.

This is the only module in the app that imports `langchain_flagsmith`. Both
classes satisfy `app.application.chat.ports.FeedbackTracker` structurally,
without importing it, like every other adapter.
"""

from collections.abc import Callable, Mapping
from typing import cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_flagsmith import AgentFlags
from langchain_flagsmith.catalog import Catalog, Fixed

ModelBuilder = Callable[[], BaseChatModel]


class FlagsmithFlags:
    """Feature flags and experiment events from one Flagsmith environment.

    Construction is safe: nothing touches the network until `wait_ready`.
    `wrap` reads flags per call from the run config's `configurable.user_id`,
    and a missing flag or a Flagsmith outage falls back to the model as built -
    it never raises onto a reply.
    """

    def __init__(
        self,
        *,
        environment_key: str,
        api_url: str,
        refresh_interval: float,
        models: Mapping[str, ModelBuilder] | None = None,
    ) -> None:
        # `models` lets the `llm_model` flag pick a model by name ("fast",
        # "smart"); the first name is the default. Without it the flag is
        # ignored and each wrapped model keeps its own model.
        catalog = (
            Catalog(
                default=next(iter(models)),
                entries=[Fixed(name, build) for name, build in models.items()],
            )
            if models
            else None
        )
        self._flags = AgentFlags(
            environment_key,
            api_url=api_url,
            catalog=catalog,
            experiments=True,
            auto_metrics=True,
            # No filesystem restart file: a container has no durable home, and
            # an unreachable Flagsmith already means fallback values.
            lkg_path=None,
            refresh_interval=refresh_interval,
        )

    def wrap(self, model: BaseChatModel) -> BaseChatModel:
        """Wrap a chat model so a `system_prompt` flag rewrites its first system message."""
        # The package returns `Any`; the contract is that wrapping a
        # `BaseChatModel` yields a `BaseChatModel`.
        return cast(BaseChatModel, self._flags.wrap(model))

    def track_feedback(self, user_id: str, score: int) -> None:
        """Send an `llm_feedback` event: 1 thumbs up, 0 thumbs down."""
        self._flags.track_feedback(user_id, float(score))

    def wait_ready(self, timeout: float) -> bool:
        """Wait for the first environment fetch; `False` means fallback values."""
        return self._flags.wait_ready(timeout)

    def flush(self) -> None:
        """Send anything buffered. Called once, at shutdown."""
        self._flags.flush()

    def close(self) -> None:
        """Stop background refresh and release resources."""
        self._flags.close()


class NullFlags:
    """No-op twin used when no Flagsmith key is configured.

    Same methods as `FlagsmithFlags`, fully type-checked, so composition wires
    it without a branch and every caller runs the exact same call shape with
    nothing leaving the process.
    """

    def wrap(self, model: BaseChatModel) -> BaseChatModel:
        return model

    def track_feedback(self, user_id: str, score: int) -> None:
        return None

    def wait_ready(self, timeout: float) -> bool:
        return True

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None
