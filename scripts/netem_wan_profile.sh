#!/usr/bin/env bash
set -euo pipefail
IFACE="${1:?usage: netem_wan_profile.sh <iface> <delay_ms> <loss_pct> [duration_s]}"
DELAY_MS="${2:?delay_ms required}"
LOSS_PCT="${3:?loss_pct required}"
DURATION="${4:-60}"
cleanup() {
  tc qdisc del dev "$IFACE" root 2>/dev/null || true
}
trap cleanup EXIT INT TERM
tc qdisc replace dev "$IFACE" root netem delay "${DELAY_MS}ms" loss "${LOSS_PCT}%"
echo "netem active on $IFACE delay=${DELAY_MS}ms loss=${LOSS_PCT}% for ${DURATION}s"
sleep "$DURATION"
