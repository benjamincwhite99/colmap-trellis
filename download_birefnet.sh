#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_ETAG_TIMEOUT=30

iface="$(ip route show default | awk '/default/ {print $5; exit}')"
qdisc="$(tc qdisc show dev "$iface" 2>/dev/null || true)"
restore_qdisc=""
if echo "$qdisc" | grep -q '^qdisc mq '; then
    restore_qdisc="mq"
elif [ -z "$qdisc" ] || echo "$qdisc" | grep -q '^qdisc noqueue '; then
    restore_qdisc="delete"
fi

cleanup() {
    if [ "$restore_qdisc" = "mq" ]; then
        sudo -n tc qdisc replace dev "$iface" root mq 2>/dev/null || true
    else
        sudo -n tc qdisc del dev "$iface" root 2>/dev/null || true
    fi
    echo "[hf] qdisc restored ($restore_qdisc)"
}
trap cleanup EXIT INT TERM

sudo -n tc qdisc replace dev "$iface" root tbf rate 40mbit burst 1mbit latency 500ms
echo "[hf] transport=http, workers=1, WSL rate_limit=40mbit on $iface"

~/.venvs/reconviagen-sm120/bin/python -c '
from huggingface_hub import snapshot_download
d = snapshot_download("ZhengPeng7/BiRefNet", max_workers=1)
print(f"[diag] BiRefNet snapshot at {d}")
print("BIREFNET_OK")
'
