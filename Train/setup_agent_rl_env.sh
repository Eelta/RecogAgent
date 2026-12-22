#!/usr/bin/env bash
set -euo pipefail

# Use an isolated environment for ART and its pinned dependencies.
RL_ENV="${RL_ENV:-$HOME/.venv-agent-rl}"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -x "${UV_BIN}" ]]; then
    echo "Install uv or set UV_BIN to its executable path."
    exit 2
fi

if [[ ! -e "${RL_ENV}" ]]; then
    "${UV_BIN}" venv --python /usr/bin/python3.12 "${RL_ENV}"
elif [[ ! -x "${RL_ENV}/bin/python" ]]; then
    echo "${RL_ENV} exists but is not a usable Python environment."
    exit 2
else
    echo "Reusing existing ${RL_ENV}; only declared requirements will be reconciled."
fi
"${UV_BIN}" pip install \
    --python "${RL_ENV}/bin/python" \
    --requirement "${PROJECT_ROOT}/Train/requirements-agent-rl.txt"
"${UV_BIN}" pip check --python "${RL_ENV}/bin/python"

# The trainer deliberately ignores CLI arguments and reads Train/train.json.
# Call the preflight function directly so setup never follows run.command=train.
(
    cd "${PROJECT_ROOT}"
    "${RL_ENV}/bin/python" -c \
        'from Train.LangChain_Agent_RL import DEFAULT_TRAIN_CONFIG, _load_train_config, _runtime_from_json_config, run_preflight; config = _load_train_config(DEFAULT_TRAIN_CONFIG); raise SystemExit(run_preflight(_runtime_from_json_config(config), config))'
)

echo "Environment ready. Activate it with: source ${RL_ENV}/bin/activate"
