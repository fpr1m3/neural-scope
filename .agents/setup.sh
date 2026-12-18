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

# 3. Verify toolchain
echo "[env-setup] Ready: tailcat $(tailcat version) | $(.venv/bin/python -c 'import neural_scope; print("neural-scope", neural_scope.__version__)')"
