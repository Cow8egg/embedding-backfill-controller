#!/usr/bin/env bash
# Usage: bash ci/guard.sh [extra temporary output directory ...] from the checkout.
# Requires a full clone. CI bootstraps Gitleaks on Linux x86_64.
set -euo pipefail
umask 077
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT TERM
if [[ $(git rev-parse --is-shallow-repository) != false ]]; then
  echo 'Fetch full history before scanning.' >&2
  exit 2
fi
if [[ -n ${CI:-} || ! -x $(command -v gitleaks || true) ]]; then
  [[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Install Gitleaks 8.30.1 locally.' >&2; exit 2; }
  curl -fsSL --max-time 120 --retry 2 https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz -o "$scratch/tool.tgz"
  echo "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb  $scratch/tool.tgz" | sha256sum -c -
  tar -xzf "$scratch/tool.tgz" -C "$scratch" gitleaks
  export PATH="$scratch:$PATH"
fi
unset GITLEAKS_CONFIG GITLEAKS_CONFIG_TOML
printf '[extend]\nuseDefault = true\n' > "$scratch/rules.toml"
flags=(--config "$scratch/rules.toml" --gitleaks-ignore-path "$scratch" --ignore-gitleaks-allow --redact --no-banner --max-archive-depth 1 --timeout 240)
gitleaks version
gitleaks git "${flags[@]}" --log-opts="--all --full-history" .
# CI checkouts and feature branches need the same index check.
git checkout-index --all --prefix="$scratch/index/"
gitleaks dir "${flags[@]}" "$scratch/index"
# Include untracked and ignored outputs. Refuse residual state even if the
# credential is too short or too low-entropy for content heuristics.
git log --all --name-only --format= -z > "$scratch/paths"
git ls-files -z >> "$scratch/paths"
for tree in . "$@"; do
  [[ -d "$tree" && ! -L "$tree" ]] || exit 2
  find "$tree" -name .git -prune -o -type f -print0 >> "$scratch/paths"
  gitleaks dir "${flags[@]}" "$tree"
done
while IFS= read -r -d '' path; do
  case "${path##*/}" in
    *.tfstate*|*.tfstate.d|terraform.tfplan|*.plan.json|*.p8|*.kdbx|*.ovpn|*.pgpass|*.pgdump|*.tfout|*.swx|*.orig|*.bak.*|*.tmp.*|*.swo|.netrc|.vault-token|vault-init.json|unseal.json|*.p12.bak|id_ed25519|application_default_credentials.json|*.hprof|*.tfplan*|*.tfvars*|*.plan|.env|.env.*|*.pem|*.key|*.p12|*.pfx|*.jks|*kubeconfig*|*.swp|*.bak|*.tmp|*~|.Rhistory|.RData|credentials.json|id_rsa|*.sql.gz|*.dump|*.sqlite*|*.db|*.db-wal|*.db-shm)
      echo 'Sensitive state, database, key or temporary file detected. Inspect privately.' >&2
      exit 1 ;;
  esac
done < "$scratch/paths"
