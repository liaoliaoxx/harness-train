#!/usr/bin/env bash
set -u

interval_seconds="${MONITOR_INTERVAL_SECONDS:-600}"
log_file="${MONITOR_LOG_FILE:-outputs/harness-sft-rl-v3-ablations/six-experiment-monitor.log}"

names=(
  success-correct-57
  success-shuffled-57
  success-corrupted-57
  no-trace-57
  correct-15
  correct-30
)

roots=(
  outputs/harness-sft-rl-v3-ablations/sft-strict
  outputs/harness-sft-rl-v3-ablations/sft-shuffled-strict
  outputs/harness-sft-rl-v3-ablations/sft-corrupted-strict
  outputs/harness-sft-rl-v3-ablations/sft-no-trace
  outputs/harness-sft-rl-v3-ablations/sft-correct-15
  outputs/harness-sft-rl-v3-ablations/sft-correct-30
)

mkdir -p "$(dirname "$log_file")"

while true; do
  timestamp="$(date --iso-8601=seconds)"
  terminal_count=0
  printf '\n[%s]\n' "$timestamp" | tee -a "$log_file"
  for index in "${!names[@]}"; do
    name="${names[$index]}"
    root="${roots[$index]}"
    manifest="$root/manifests/experiment.json"
    checkpoint="$root/checkpoints/sft_only.json"
    status="missing"
    phase="-"
    iteration="-"
    candidate="-"
    pid="-"
    alive="no"
    failure="-"

    if [[ -f "$manifest" ]]; then
      status="$(jq -r '.status // "unknown"' "$manifest")"
      phase="$(jq -r '.phase // "-"' "$manifest")"
      launch_rel="$(jq -r '.activeLaunch // empty' "$manifest")"
      failure="$(jq -r '.failure.message // "-"' "$manifest")"
      if [[ -n "$launch_rel" && -f "$root/manifests/launches/$launch_rel/launch.json" ]]; then
        pid="$(jq -r '.pid // "-"' "$root/manifests/launches/$launch_rel/launch.json")"
        if [[ "$pid" != "-" ]] && kill -0 "$pid" 2>/dev/null; then
          alive="yes"
        fi
      fi
    fi
    if [[ -f "$checkpoint" ]]; then
      iteration="$(jq -r '.iteration // 0' "$checkpoint")"
      candidate="$(jq -r '.currentCandidateId // "-"' "$checkpoint")"
    fi
    if [[ "$status" == "completed" || "$status" == "partial_complete" || "$status" == "failed" ]]; then
      terminal_count=$((terminal_count + 1))
    fi
    printf '%s\tstatus=%s\tphase=%s\titeration=%s\tcandidate=%s\tpid=%s\talive=%s\tfailure=%s\n' \
      "$name" "$status" "$phase" "$iteration" "$candidate" "$pid" "$alive" "$failure" | tee -a "$log_file"
  done
  if [[ "$terminal_count" -eq "${#names[@]}" ]]; then
    printf '[%s] all experiments reached a terminal state\n' "$timestamp" | tee -a "$log_file"
    exit 0
  fi
  sleep "$interval_seconds"
done
