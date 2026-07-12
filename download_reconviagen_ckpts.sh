#!/usr/bin/env bash
# Wi-Fi-safe checkpoint fetch for ReconViaGen, mirroring aiworker/setup_env.sh's
# hf_snapshot() guard: HF Xet transport (many parallel range connections) has
# twice wedged this workstation's Wi-Fi driver under multi-GB snapshots. Use
# ordinary HTTP, one file at a time, plus a temporary WSL-only bandwidth cap
# that is removed on success, failure, or Ctrl+C.
set -euo pipefail

VENV=~/.venvs/reconviagen/bin
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_ETAG_TIMEOUT=30
HF_DOWNLOAD_LIMIT_MBIT="${HF_DOWNLOAD_LIMIT_MBIT:-40}"

download_snapshots() {
    "$VENV/python" -c '
from huggingface_hub import snapshot_download
for repo in ["Stable-X/trellis-vggt-v0-2", "Stable-X/vggt-object-v0-1"]:
    print(f"[hf] downloading {repo} ...", flush=True)
    d = snapshot_download(repo, max_workers=1)
    print(f"[diag] {repo} snapshot at {d}", flush=True)
print("RECONVIAGEN_CKPTS_OK")
'
}

iface="$(ip route show default | awk '/default/ {print $5; exit}')"
qdisc="$(tc qdisc show dev "$iface" 2>/dev/null || true)"
restore_qdisc=""
if echo "$qdisc" | grep -q '^qdisc mq '; then
    restore_qdisc="mq"
elif [ -z "$qdisc" ] || echo "$qdisc" | grep -q '^qdisc noqueue '; then
    restore_qdisc="delete"
fi

if [ -n "$iface" ] && command -v tc >/dev/null && sudo -n true 2>/dev/null && [ -n "$restore_qdisc" ]; then
    echo "[hf] transport=http, workers=1, WSL rate_limit=${HF_DOWNLOAD_LIMIT_MBIT}mbit on $iface"
    (
        cleanup_hf_rate() {
            if [ "$restore_qdisc" = "mq" ]; then
                sudo -n tc qdisc replace dev "$iface" root mq 2>/dev/null || true
            else
                sudo -n tc qdisc del dev "$iface" root 2>/dev/null || true
            fi
            echo "[hf] qdisc restored ($restore_qdisc)"
        }
        trap cleanup_hf_rate EXIT INT TERM
        sudo -n tc qdisc replace dev "$iface" root tbf \
            rate "${HF_DOWNLOAD_LIMIT_MBIT}mbit" burst 1mbit latency 500ms
        download_snapshots
    )
else
    echo "[warn] WSL rate limit unavailable; HTTP remains serialized to one worker"
    download_snapshots
fi
