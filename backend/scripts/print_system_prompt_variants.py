"""Print the two Flagsmith variant values, ready to paste into the dashboard.

The app wraps its chat model with `flags.wrap(...)`, which REPLACES the system
message with the flag value. It does not append to the app's own prompt. Each
variant must therefore carry the whole prompt from `settings.llm_system_prompt`
plus its own style block. Copying the prompt by hand risks drift when
`backend/app/settings.py` changes.

Run from `backend/` with `uv run python scripts/print_system_prompt_variants.py`.
"""

# ruff: noqa: T201  # a CLI that prints the values it exists to print

import sys
from pathlib import Path

# `python scripts/x.py` puts `scripts/` on sys.path, not the backend root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.settings import get_settings

BRIEF_STYLE = (
    "Give the answer first, in at most 3 bullet points. Keep the whole reply under 120 words.\n"
    "Put sources as a short list at the end. No intro, no recap."
)

DEEP_DIVE_STYLE = (
    "Explain the answer fully, with short sections and the source named next to each claim.\n"
    "End with one suggested follow-up question the user could ask next."
)


def main() -> None:
    """Print each variant as a fenced block with its dashboard label."""
    prompt = get_settings().llm_system_prompt
    for name, style in (("brief", BRIEF_STYLE), ("deep_dive", DEEP_DIVE_STYLE)):
        print(f'=== {name} (paste into Flagsmith variant "{name}") ===')
        print("```")
        print(prompt)
        print()
        print(style)
        print("```")
        print()


if __name__ == "__main__":
    main()
