# Apex KG Console

The Console has two independently deployed Python runtimes:

- a thin Streamlit UI that calls only the Agent API;
- a private FastAPI Agent API that authenticates IAP users and persists their
  owner-only investigation threads in Firestore.

Neither runtime has Neo4j credentials or direct graph access.

## Development

```sh
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Local mock authentication must be enabled explicitly with `ENV=local` and
`MOCK_AUTH=true`. The API accepts `X-Test-Identity` only in that mode.

## Run

Start the production Agent API factory:

```sh
uv run uvicorn apex_kg_console.api:production_app --factory
```

Start Streamlit with the private Agent API URL:

```sh
AGENT_API_URL=https://agent-api.internal \
  uv run streamlit run src/apex_kg_console/streamlit_app.py
```

Production configuration uses `IAP_AUDIENCE`, `VIEWER_GROUP`,
`PROPOSER_GROUP`, `REVIEWER_GROUP`, and optional `FIRESTORE_COLLECTION`
environment variables.
