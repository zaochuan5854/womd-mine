#!/usr/bin/env bash
# Regenerate Python protobuf modules from the vendored proto files.
# Requires the dev dependency grpcio-tools (installed by `uv sync`).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=src/womdmine/protos
rm -rf "${OUT:?}"
mkdir -p "${OUT}"
uv run python -m grpc_tools.protoc \
    -I proto \
    --python_out="${OUT}" \
    proto/waymo_open_dataset/protos/scenario.proto \
    proto/waymo_open_dataset/protos/map.proto \
    proto/waymo_open_dataset/protos/vector.proto

# Rewrite absolute imports from the proto include root to package-relative imports.
uv run python - "${OUT}" <<'PY'
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for path in root.rglob("_pb2.py"):
    text = path.read_text()
    text = text.replace(
        "from waymo_open_dataset.protos import ",
        "from . import ",
    )
    path.write_text(text)
    path.parent.mkdir(parents=True, exist_ok=True)
for path in root.rglob("*"):
    if path.is_dir() and not (path / "__init__.py").exists():
        (path / "__init__.py").write_text("")
# The package root also gets an __init__.py.
(root / "__init__.py").touch()
PY

uv run ruff format "${OUT}" >/dev/null 2>&1 || true
find "${OUT}" -name '__pycache__' -type d -prune -exec rm -rf {} +
echo "Generated protobuf modules in ${OUT}"
