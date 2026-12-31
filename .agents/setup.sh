#!/usr/bin/env bash
set -euo pipefail

# Idempotent environment setup for neural-scope (tailcat + Python dev venv).
TAILCAT_VERSION="${TAILCAT_VERSION:-0.8.0}"

# Ensure ~/.bashrc exports apply in non-interactive shells
if [ -f "$HOME/.bashrc" ]; then
  sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
else
  touch "$HOME/.bashrc"
fi

# 1. Install tailcat (checksum-verified release binary, with go install fallback)
install_tailcat() {
  if command -v tailcat >/dev/null 2>&1; then
    echo "[env-setup] tailcat already installed: $(command -v tailcat) ($(tailcat version 2>/dev/null || true))"
    return 0
  fi

  local os arch
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  case "$(uname -m)" in
    x86_64|amd64) arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
    armv7l|armv7) arch="armv7" ;;
    *) arch="" ;;
  esac

  local install_dir="$HOME/.local/bin"
  if [ -d /go/bin ] && [ -w /go/bin ]; then
    install_dir="/go/bin"
  else
    mkdir -p "$install_dir"
  fi

  if [ "$os" = "linux" ] && [ -n "$arch" ]; then
    local tmpdir tarball base_url
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "${tmpdir:-}"' RETURN
    tarball="tailcat_${TAILCAT_VERSION}_linux_${arch}.tar.gz"
    base_url="https://github.com/tailscale/tailcat/releases/download/v${TAILCAT_VERSION}"

    echo "[env-setup] Installing tailcat v${TAILCAT_VERSION} (${os}/${arch})..."
    if curl -fsSL "${base_url}/checksums.txt" -o "${tmpdir}/checksums.txt" \
      && curl -fsSL "${base_url}/${tarball}" -o "${tmpdir}/${tarball}"; then
      :
    elif command -v gh >/dev/null 2>&1; then
      gh release download "v${TAILCAT_VERSION}" --repo tailscale/tailcat \
        -p "${tarball}" -p checksums.txt -D "${tmpdir}" --clobber
    else
      echo "[env-setup] Failed to download tailcat release assets" >&2
      return 1
    fi

    (cd "${tmpdir}" && awk -v f="${tarball}" '$2 == f' checksums.txt | sha256sum -c -)
    tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}" tailcat
    install -m 0755 "${tmpdir}/tailcat" "${install_dir}/tailcat"
    if [ "$install_dir" != "$HOME/.local/bin" ]; then
      mkdir -p "$HOME/.local/bin"
      install -m 0755 "${tmpdir}/tailcat" "$HOME/.local/bin/tailcat"
    fi
  elif command -v go >/dev/null 2>&1; then
    echo "[env-setup] Building tailcat v${TAILCAT_VERSION} via go install..."
    go install "github.com/tailscale/tailcat/cmd/tailcat@v${TAILCAT_VERSION}"
  else
    echo "[env-setup] Unsupported platform (${os}/$(uname -m)) and go toolchain not found" >&2
    return 1
  fi
}

install_tailcat

grep -qxF 'export PATH="$HOME/.local/bin:$PATH"' "$HOME/.bashrc" \
  || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
export PATH="$HOME/.local/bin:/go/bin:$PATH"

# 2. Ensure uv and Python dev environment (.venv) are ready
if ! command -v uv >/dev/null 2>&1; then
  echo "[env-setup] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "[env-setup] Syncing neural-scope Python dev environment..."
uv venv --allow-existing --quiet
uv pip install --python .venv/bin/python --quiet -e ".[dev]"

# 3. Install workspace-scoped Understand-Anything plugin
UA_COMMIT="${UA_COMMIT:-c52a8315e7e6df3c56cac6313a3d3dd9cbd7900a}"
UA_PLUGIN_DIR=".agents/plugins/understand-anything"

install_understand_anything() {
  if [ -f "$UA_PLUGIN_DIR/.ua-installed-commit" ] \
    && [ "$(cat "$UA_PLUGIN_DIR/.ua-installed-commit")" = "$UA_COMMIT" ] \
    && node "$UA_PLUGIN_DIR/scripts/check-core-build.mjs" >/dev/null 2>&1 \
    && [ -f "$UA_PLUGIN_DIR/dist/index.js" ] \
    && [ -d "$UA_PLUGIN_DIR/packages/viewer/dist" ]; then
    echo "[env-setup] understand-anything already ready (${UA_COMMIT:0:7})"
    return 0
  fi

  if ! command -v node >/dev/null 2>&1; then
    echo "[env-setup] node is required to install Understand-Anything" >&2
    return 1
  fi

  if ! command -v pnpm >/dev/null 2>&1; then
    echo "[env-setup] Installing pnpm..."
    if command -v corepack >/dev/null 2>&1; then
      corepack enable && corepack prepare pnpm@latest --activate
    else
      npm install -g pnpm
    fi
  fi

  local tmpdir extracted_root
  tmpdir="$(mktemp -d)"
  trap 'rm -rf "${tmpdir:-}"' RETURN

  echo "[env-setup] Downloading Understand-Anything (${UA_COMMIT:0:7})..."
  if ! curl -fsSL "https://github.com/KnowifyLab/Understand-Anything/archive/${UA_COMMIT}.tar.gz" -o "${tmpdir}/ua.tar.gz"; then
    if command -v gh >/dev/null 2>&1; then
      gh api "repos/KnowifyLab/Understand-Anything/tarball/${UA_COMMIT}" > "${tmpdir}/ua.tar.gz"
    else
      echo "[env-setup] Failed to download Understand-Anything archive" >&2
      return 1
    fi
  fi

  rm -rf "$UA_PLUGIN_DIR"
  mkdir -p "$UA_PLUGIN_DIR"
  tar -xzf "${tmpdir}/ua.tar.gz" -C "${tmpdir}"
  extracted_root="$(find "${tmpdir}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  cp -a "${extracted_root}/understand-anything-plugin/." "$UA_PLUGIN_DIR/"

  echo "[env-setup] Installing and building Understand-Anything plugin..."
  (
    cd "$UA_PLUGIN_DIR"
    grep -qxF "  '@tree-sitter-grammars/tree-sitter-hcl': true" pnpm-workspace.yaml \
      || printf "  '@tree-sitter-grammars/tree-sitter-hcl': true\n" >> pnpm-workspace.yaml
    grep -qxF "  tree-sitter-bash: true" pnpm-workspace.yaml \
      || printf "  tree-sitter-bash: true\n" >> pnpm-workspace.yaml
    pnpm install --frozen-lockfile || pnpm install
    pnpm --filter @understand-anything/core build
    pnpm run build
    pnpm --filter understand-anything-viewer build
  )
  node "$UA_PLUGIN_DIR/scripts/check-core-build.mjs"
  printf '%s\n' "$UA_COMMIT" > "$UA_PLUGIN_DIR/.ua-installed-commit"
}

install_understand_anything

# 4. Verify toolchain
echo "[env-setup] Ready: tailcat $(tailcat version) | $(.venv/bin/python -c 'import neural_scope; print("neural-scope", neural_scope.__version__)') | understand-anything (${UA_COMMIT:0:7})"
