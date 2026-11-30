#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
node scripts/sync_editor_runtime.mjs --check

vscode_name="$(node -p "require('./kedi-vscode/package.json').name")"
vscode_version="$(node -p "require('./kedi-vscode/package.json').version")"
vscode_vsix="kedi-vscode/${vscode_name}-${vscode_version}.vsix"
zed_version="$(
  grep -E '^version[[:space:]]*=' kedi-zed/extension.toml \
    | sed -E 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/'
)"
zed_archive="dist/kedi-zed-${zed_version//./}.zip"

echo "==> Verifying submodule pins..."
if git submodule status --recursive | grep -E '^[-+]'; then
  echo "Submodule pins are uninitialized or out of sync with the superproject."
  git submodule status --recursive
  exit 1
fi

# tree-sitter-cli's install script downloads the tree-sitter binary from a GitHub release,
# which sometimes fails transiently (seen twice on 2026-11-30). Retry that install only.
retry() {
  local attempt
  for attempt in 1 2 3; do
    "$@" && return 0
    if [[ "$attempt" -lt 3 ]]; then
      echo "Attempt $attempt of '$*' failed; retrying in $((attempt * 15)) s..."
      sleep $((attempt * 15))
    fi
  done
  return 1
}

echo "==> Building tree-sitter-kedi parser package..."
(
  cd tree-sitter-kedi
  retry npm ci
  npm run generate
)

echo "==> Compiling, bundling, and packaging kedi-vscode..."
(
  cd kedi-vscode
  npm ci
  npm run compile
  npm run bundle
  npm run package
)
node scripts/sync_editor_runtime.mjs --check

echo "==> Building and packaging kedi-zed extension..."
(
  cd kedi-zed
  cargo build --locked --release --target wasm32-wasip2

  wasm_path="target/wasm32-wasip2/release/kedi_zed.wasm"
  if [[ ! -f "$wasm_path" ]]; then
    echo "Missing wasm artifact: $wasm_path"
    exit 1
  fi
  # Zed loads a component, not the core module produced by wasm32-wasip1.
  node -e '
    const fs = require("node:fs");
    const header = fs.readFileSync(process.argv[1]).subarray(0, 8).toString("hex");
    if (header !== "0061736d0d000100") {
      throw new Error("Zed extension must be a WebAssembly component");
    }
  ' "$wasm_path"

  staging="$(mktemp -d)"
  trap 'rm -rf "$staging"' EXIT
  cp extension.toml "$staging/"
  cp "$wasm_path" "$staging/extension.wasm"
  cp -R languages snippets debug_adapter_schemas LICENSE "$staging/"
  mkdir -p "$staging/embedded-python-proxy"
  cp embedded-python-proxy/server.mjs "$staging/embedded-python-proxy/"

  mkdir -p "$ROOT/dist"
  rm -f "$ROOT/$zed_archive"
  (
    cd "$staging"
    zip -qr "$ROOT/$zed_archive" .
  )

  echo "Created $ROOT/$zed_archive"
)

test -f "$vscode_vsix"
test -f "$zed_archive"
echo "==> Packaged VSIX: $vscode_vsix"
echo "==> Packaged Zed archive: $zed_archive"
echo "==> Release surface checks passed."
