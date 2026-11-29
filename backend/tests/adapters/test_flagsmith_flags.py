"""The feature-flag adapters: NullFlags is a pure no-op; FlagsmithFlags builds safe.

`wait_ready` and `track_feedback` do network I/O; neither is called here.
Construction is safe by contract, so a dummy key and an unreachable URL are
enough to prove `wrap` does not touch the network to return a model.
"""

from langchain_core.language_models.chat_models import BaseChatModel

from app.adapters.feature_flags import FlagsmithFlags, NullFlags
from tests.adapters.test_chat_model import ScriptedChatModel


def scripted() -> ScriptedChatModel:
    return ScriptedChatModel(chunks=[])


class TestNullFlags:
    def test_wrap_returns_the_same_model(self) -> None:
        model = scripted()

        assert NullFlags().wrap(model) is model

    def test_track_feedback_is_a_no_op(self) -> None:
        NullFlags().track_feedback("123", 1)

    def test_wait_ready_is_true(self) -> None:
        assert NullFlags().wait_ready(0.0) is True

    def test_flush_and_close_are_no_ops(self) -> None:
        flags = NullFlags()

        flags.flush()
        flags.close()


class TestFlagsmithFlags:
    def test_construction_with_a_dummy_key_is_safe_no_network(self) -> None:
        FlagsmithFlags(
            environment_key="ser.dummy",
            api_url="http://flagsmith.invalid",
            refresh_interval=60.0,
        )

    def test_wrap_returns_a_base_chat_model_that_is_not_the_input(self) -> None:
        flags = FlagsmithFlags(
            environment_key="ser.dummy",
            api_url="http://flagsmith.invalid",
            refresh_interval=60.0,
        )
        model = scripted()

        wrapped = flags.wrap(model)

        assert isinstance(wrapped, BaseChatModel)
        assert wrapped is not model

    def test_models_mapping_builds_a_catalog_whose_default_is_the_first_name(self) -> None:
        built = 0

        def build() -> BaseChatModel:
            nonlocal built
            built += 1
            return scripted()

        flags = FlagsmithFlags(
            environment_key="ser.dummy",
            api_url="http://flagsmith.invalid",
            refresh_interval=60.0,
            models={"smart": build, "fast": build},
        )

        catalog = flags._flags.catalog
        assert catalog is not None
        assert catalog.default == "smart"
        assert list(catalog.entries) == ["smart", "fast"]
        # Builders run on the first flag pick, never at construction.
        assert built == 0

    def test_no_models_means_no_catalog(self) -> None:
        flags = FlagsmithFlags(
            environment_key="ser.dummy",
            api_url="http://flagsmith.invalid",
            refresh_interval=60.0,
        )

        assert flags._flags.catalog is None
