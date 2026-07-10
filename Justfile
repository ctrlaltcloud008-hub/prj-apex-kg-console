# Apex KG Console — local dev against the Dockerised Neo4j + service-graph MCP.
#
# Prereqs running in Docker: neo4j (7687) and graph-builder MCP (:8090).
# Chat model is pluggable via MODEL_PROVIDER:
#   vertex   (default) — Gemini on Vertex AI; needs `just auth-gcp`
#   anthropic          — Claude via Anthropic API; needs `just auth`
#
# QUICKSTART (three terminals, in this repo):
#   just auth-gcp     # once — Google login for Vertex (or `just auth` for Claude)
#   just firestore    # terminal 1 — thread/message store on :8081
#   just api          # terminal 2 — Agent API on :8096
#   just ui           # terminal 3 — Streamlit chat on :8501
# Then open http://localhost:8501, click Open on a thread, and ask a question.
# To use Claude instead of Gemini: `MODEL_PROVIDER=anthropic just api`.

project        := env_var_or_default("GOOGLE_CLOUD_PROJECT", "apex-local")
firestore_host := env_var_or_default("FIRESTORE_EMULATOR_HOST", "localhost:8081")
mcp_endpoint   := env_var_or_default("MCP_ENDPOINT", "http://localhost:8090/mcp")
agent_api_url  := env_var_or_default("AGENT_API_URL", "http://localhost:8096")
identity       := env_var_or_default("TEST_IDENTITY", "engineer@apex.local")
provider       := env_var_or_default("MODEL_PROVIDER", "vertex")
vertex_project := env_var_or_default("VERTEX_PROJECT", "apex-494315")
vertex_location := env_var_or_default("VERTEX_LOCATION", "us-central1")
vertex_model   := env_var_or_default("VERTEX_MODEL", "gemini-2.5-flash")

# List recipes.
default:
    @just --list

# Install/refresh dependencies.
sync:
    uv sync

# Log in to Anthropic (opens a browser; stores a profile the SDK auto-reads).
auth:
    ant auth login

# Show which Anthropic credential/profile is active.
auth-status:
    ant auth status

# Log in to Google Cloud for Vertex AI (Application Default Credentials).
auth-gcp:
    gcloud auth application-default login

# Start the Firestore emulator (foreground). Run in its own terminal.
firestore:
    gcloud beta emulators firestore start \
      --host-port={{firestore_host}} --project={{project}}

# Start the private Agent API wired to the selected model + live MCP.
api:
    GOOGLE_CLOUD_PROJECT={{project}} \
    FIRESTORE_EMULATOR_HOST={{firestore_host}} \
    MCP_ENDPOINT={{mcp_endpoint}} \
    MODEL_PROVIDER={{provider}} \
    VERTEX_PROJECT={{vertex_project}} \
    VERTEX_LOCATION={{vertex_location}} \
    VERTEX_MODEL={{vertex_model}} \
    uv run uvicorn apex_kg_console.api:local_app --factory \
      --host 0.0.0.0 --port 8096

# Start the Streamlit chat UI (foreground). Run after `just api`.
ui:
    AGENT_API_URL={{agent_api_url}} TEST_IDENTITY={{identity}} \
    uv run streamlit run src/apex_kg_console/streamlit_app.py

# Smoke-test the MCP read path against live Neo4j (no Anthropic key needed).
check-mcp service="prj-apex-ingestion-service":
    uv run python -c "from apex_kg_console.mcp_tools import McpReadTools; \
      import json; r=McpReadTools('{{mcp_endpoint}}').call('get_service_subgraph', {'service_name':'{{service}}'}); \
      print(r['freshness']); print(r['facts'][0][:600])"

# Tests / lint.
test:
    uv run pytest

lint:
    uv run ruff check . && uv run ruff format --check .
