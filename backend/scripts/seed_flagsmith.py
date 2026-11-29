"""Seed a local self-hosted Flagsmith for the talk-to-web A/B demo.

Creates a project `talk-to-web`, one environment, the `system_prompt`
multivariate flag (control = deep dive, the `brief` variant at 50%), the `llm_*`
metrics, a RUNNING experiment with `llm_feedback` as the goal, and a
server-side key.
Safe to run twice: everything is get-or-create.

Mirrors the admin API calls in the langchain-flagsmith repo's
`starter/flagsmith_api.py`, trimmed to what this demo seeds.

Prereqs: the Flagsmith from the langchain-flagsmith compose stack on port 8000.
Admin login comes from that stack (password in its .flagsmith/keys.env, or
`docker inspect langchain-flagsmith-agent-1`).

    cd backend
    FLAGSMITH_ADMIN_PASSWORD=... uv run python scripts/seed_flagsmith.py

With no password given, the saved one in .env.flagsmith-seed is reused.
"""

# ruff: noqa: T201  # a CLI that handles its own local credentials

import os
import pathlib
import sys
from typing import Any

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from print_system_prompt_variants import (
    BRIEF_STYLE,
    DEEP_DIVE_STYLE,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.settings import get_settings

BASE = os.environ.get("FLAGSMITH_URL", "http://localhost:8000").rstrip("/")
# The app reads the environment document through this URL. Compose runs the
# backend in a container, so localhost would point at the container itself.
DEFAULT_APP_URL = "http://host.docker.internal:8000/api/v1/"
ORG, PROJECT, ENV_NAME = "Agent Org", "talk-to-web", "talk-to-web"
EXPERIMENT = "brief-vs-deep-dive"
# Share of users the `brief` variant gets. Everyone else sees the control value,
# the deep dive, so the experiment compares brief against a real baseline.
BRIEF_SHARE = 50.0
STATE = pathlib.Path(__file__).resolve().parents[1] / ".env.flagsmith-seed"
# Metric name, event, aggregation, direction (same set the package's examples use).
METRICS = [
    ("llm_feedback", "llm_feedback", "mean", "up"),
    ("llm_tokens", "llm_tokens", "sum", "down"),
    ("llm_latency_ms", "llm_latency_ms", "mean", "down"),
]


class Api:
    """Only the management calls this seeder needs. Auth: `Authorization: Token`."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.http = requests.Session()
        self.token: str | None = None

    def req(self, method: str, path: str, ok: tuple[int, ...] = (200, 201, 204), **kw: Any) -> Any:
        headers = kw.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        r = self.http.request(method, f"{self.base}{path}", headers=headers, timeout=30, **kw)
        if r.status_code not in ok:
            raise RuntimeError(f"{method} {path} -> {r.status_code} {r.text[:300]}")
        return r.json() if r.content and "json" in r.headers.get("content-type", "") else r.text

    @staticmethod
    def results(data: Any) -> list[dict[str, Any]]:
        return data["results"] if isinstance(data, dict) and "results" in data else data

    def login(self, email: str, password: str) -> None:
        self.token = self.req(
            "POST",
            "/api/v1/auth/login/",
            ok=(200,),
            json={"email": email, "password": password},
        )["key"]


def one_of(api: Api, path: str, match: str, key: str = "name", **params: Any) -> dict[str, Any]:
    """The row whose `key` equals `match`, or None."""
    for row in api.results(api.req("GET", path, params=params or None)):
        if row.get(key) == match:
            return row
    return {}


def get_or_create(api: Api, path: str, body: dict[str, Any], match: str, **params: Any) -> dict:
    found = one_of(api, path, match, **params)
    return found or api.req("POST", path, json=body)


def server_key_works(key: str) -> bool:
    try:
        r = requests.get(
            f"{BASE}/api/v1/environment-document/",
            headers={"X-Environment-Key": key},
            timeout=10,
        )
    except requests.RequestException:
        return False
    return r.status_code == 200


def upsert_env_file(path: pathlib.Path, updates: dict[str, str]) -> None:
    """Rewrite `path` with each `updates` key set, keeping every other line."""
    lines = path.read_text().splitlines() if path.exists() else []
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        name = line.partition("=")[0]
        if name in updates:
            if name not in seen:
                out.append(f"{name}={updates[name]}")
                seen.add(name)
            continue  # a duplicate (last-wins in pydantic) is dropped
        out.append(line)
    for name, value in updates.items():
        if name not in seen:
            if out and out[-1].strip():
                out.append("")
            out.append(f"{name}={value}")
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    email = os.environ.get("FLAGSMITH_ADMIN_EMAIL", "admin@example.com")
    saved: dict[str, str] = {}
    if STATE.exists():
        for line in STATE.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip():
                saved[k.strip()] = v.strip()
    password = os.environ.get("FLAGSMITH_ADMIN_PASSWORD") or saved.get("ADMIN_PASSWORD", "")
    if not password:
        sys.exit("set FLAGSMITH_ADMIN_PASSWORD (the local Flagsmith admin password)")

    api = Api(BASE)
    api.login(email, password)
    org = get_or_create(api, "/api/v1/organisations/", {"name": ORG}, ORG)
    try:
        project = get_or_create(
            api,
            "/api/v1/projects/",
            {"name": PROJECT, "organisation": org["id"]},
            PROJECT,
            organisation=org["id"],
        )
    except RuntimeError as err:
        # This Flagsmith build lets an org admin add environments but not
        # projects. Fall back to the org's first project: the demo then sits
        # next to the package examples, one environment per app.
        if "403" not in str(err):
            raise
        projects = api.results(
            api.req("GET", "/api/v1/projects/", params={"organisation": org["id"]})
        )
        if not projects:
            raise
        project = projects[0]
        print(f"note: could not create a project ({err}); using {project['name']!r}")
    env = get_or_create(
        api,
        "/api/v1/environments/",
        {"name": ENV_NAME, "project": project["id"]},
        ENV_NAME,
        project=project["id"],
    )
    ek, pid = env["api_key"], project["id"]

    # Each value is the app's own prompt plus one style block.
    base_prompt = get_settings().llm_system_prompt
    brief, deep = base_prompt + "\n\n" + BRIEF_STYLE, base_prompt + "\n\n" + DEEP_DIVE_STYLE

    existing = {
        f["name"]: f
        for f in api.results(
            api.req("GET", f"/api/v1/projects/{pid}/features/", params={"page_size": 200})
        )
    }
    existing.get("agent_enabled") or api.req(
        "POST",
        f"/api/v1/projects/{pid}/features/",
        json={"name": "agent_enabled", "default_enabled": True, "is_server_key_only": True},
    )
    prompt = existing.get("system_prompt") or api.req(
        "POST",
        f"/api/v1/projects/{pid}/features/",
        json={
            "name": "system_prompt",
            "default_enabled": True,
            "initial_value": deep,
            "is_server_key_only": True,
            "type": "MULTIVARIATE",
            "multivariate_options": [
                {"type": "unicode", "string_value": brief, "default_percentage_allocation": 50},
                {"type": "unicode", "string_value": deep, "default_percentage_allocation": 0},
            ],
        },
    )
    # Nested creation leaves `key` null, and the SDK then reports variant=None:
    # no exposure, no events. Missing options are POSTed with the key inline;
    # existing ones are PUT back whole (PATCH of `key` alone is a server 500).
    options = {o["string_value"]: o for o in prompt["multivariate_options"]}
    for value, key in ((brief, "brief"), (deep, "deep_dive")):
        if value in options and options[value].get("key") == key:
            continue
        if value not in options:
            options[value] = api.req(
                "POST",
                f"/api/v1/projects/{pid}/features/{prompt['id']}/mv-options/",
                json={
                    "type": "unicode",
                    "string_value": value,
                    "default_percentage_allocation": BRIEF_SHARE if key == "brief" else 0,
                    "key": key,
                    "feature": prompt["id"],
                },
            )
            continue
        opt = options[value]
        options[value] = api.req(
            "PUT",
            f"/api/v1/projects/{pid}/features/{prompt['id']}/mv-options/{opt['id']}/",
            json={
                "type": opt["type"],
                "string_value": opt["string_value"],
                "integer_value": opt.get("integer_value"),
                "boolean_value": opt.get("boolean_value"),
                "default_percentage_allocation": opt["default_percentage_allocation"],
                "key": key,
                "feature": prompt["id"],
            },
        )
    option_ids = {
        key: options[value]["id"] for value, key in ((brief, "brief"), (deep, "deep_dive"))
    }

    # This environment's split: brief at BRIEF_SHARE, deep_dive at 0, control = deep dive.
    # PATCH ignores the percentages of existing rows, so the whole state is PUT
    # (the same dance starter/flip.py performs), then the value is PATCHed flat.
    state = api.results(
        api.req(
            "GET", f"/api/v1/environments/{ek}/featurestates/", params={"feature": prompt["id"]}
        )
    )[0]
    rows = {
        r["multivariate_feature_option"]: r["id"]
        for r in state["multivariate_feature_state_values"]
    }
    mv = []
    for key, oid in option_ids.items():
        row: dict[str, Any] = {
            "multivariate_feature_option": oid,
            "percentage_allocation": BRIEF_SHARE if key == "brief" else 0.0,
        }
        if oid in rows:
            row["id"] = rows[oid]
        mv.append(row)
    api.req(
        "PUT",
        f"/api/v1/environments/{ek}/featurestates/{state['id']}/",
        json={
            "id": state["id"],
            "enabled": True,
            "feature": prompt["id"],
            "environment": env["id"],
            "feature_state_value": state["feature_state_value"],
            "multivariate_feature_state_values": mv,
        },
    )
    api.req(
        "PATCH",
        f"/api/v1/environments/{ek}/featurestates/{state['id']}/",
        json={"feature_state_value": deep},
    )

    # Events endpoint: the dashboard's "Flagsmith database" warehouse card.
    connections = api.results(api.req("GET", f"/api/v1/environments/{ek}/warehouse-connections/"))
    if not any((c.get("config") or {}).get("source") == "flagsmith_database" for c in connections):
        api.req(
            "POST",
            f"/api/v1/environments/{ek}/warehouse-connections/",
            json={"warehouse_type": "postgres", "config": {"source": "flagsmith_database"}},
        )

    metrics = {}
    for name, event, aggregation, direction in METRICS:
        metrics[name] = one_of(api, f"/api/v1/environments/{ek}/experiment-metrics/", name) or (
            api.req(
                "POST",
                f"/api/v1/environments/{ek}/experiment-metrics/",
                json={
                    "name": name,
                    "description": name,
                    "aggregation": aggregation,
                    "direction": direction,
                    "definition": {"version": 1, "event": event},
                },
            )
        )

    # The rollout must name every variant the feature has (this project's flag
    # also carries the package example's `concise` variant) — anything else is
    # a 400. Only `brief` gets variant traffic. The rest see the control.
    rollout_mv = [
        {
            "multivariate_feature_option": oid,
            "percentage_allocation": BRIEF_SHARE if key == "brief" else 0.0,
        }
        for oid, key in {o["id"]: o.get("key") for o in prompt["multivariate_options"]}.items()
    ]
    experiment = one_of(api, f"/api/v1/environments/{ek}/experiments/", EXPERIMENT) or api.req(
        "POST",
        f"/api/v1/environments/{ek}/experiments/",
        json={
            "feature": prompt["id"],
            "name": EXPERIMENT,
            "hypothesis": (
                "People use a web-search chat to get an answer fast: the brief style "
                "gets a higher thumbs-up rate than the deep dive (control)."
            ),
            "metrics": [
                {"metric": metrics["llm_feedback"]["id"], "expected_direction": "increase"}
            ],
            "experiment_rollout": {
                "enabled": True,
                "rollout_percentage": 100,
                "feature_state_value": {"type": "string", "value": deep},
                "multivariate_feature_state_values": rollout_mv,
            },
        },
    )
    # Starting twice is refused with 400; that just means it already runs.
    api.req(
        "POST",
        f"/api/v1/environments/{ek}/experiments/{experiment['id']}/start/",
        ok=(200, 201, 204, 400),
        json={},
    )
    # Creation does not reliably persist the rollout percentages, so the rollout
    # is PATCHed the way starter/flip.py does: every option named, enabled,
    # 100% rollout, brief at BRIEF_SHARE and the rest at 0.
    api.req(
        "PATCH",
        f"/api/v1/environments/{ek}/experiments/{experiment['id']}/rollout/",
        ok=(200, 201, 204),
        json={
            "enabled": True,
            "rollout_percentage": 100,
            "feature_state_value": {"type": "string", "value": deep},
            "multivariate_feature_state_values": [
                {
                    "multivariate_feature_option": oid,
                    "percentage_allocation": BRIEF_SHARE if key == "brief" else 0.0,
                }
                for oid, key in {o["id"]: o.get("key") for o in options.values()}.items()
            ],
        },
    )

    key = saved.get("FLAGSMITH_ENVIRONMENT_KEY", "")
    if not (key and server_key_works(key)):
        key = api.req("POST", f"/api/v1/environments/{ek}/api-keys/", json={"name": "talk-to-web"})[
            "key"
        ]
    STATE.write_text(f"ADMIN_PASSWORD={password}\nFLAGSMITH_ENVIRONMENT_KEY={key}\n")

    app_env = STATE.parent / ".env"
    upsert_env_file(
        app_env,
        {
            "FLAGSMITH_ENVIRONMENT_KEY": key,
            "FLAGSMITH_API_URL": DEFAULT_APP_URL,
        },
    )
    print(f"seed ok: project {PROJECT}, environment {ENV_NAME}")
    print(f"  flag system_prompt: control = deep dive, brief at {BRIEF_SHARE:.0f}%")
    print(f"  experiment {EXPERIMENT} started")
    print(f"  app env updated: backend/.env (api url {DEFAULT_APP_URL})")
    print(f"  dashboard: {BASE}  login: {email}")


if __name__ == "__main__":
    main()
