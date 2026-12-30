#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-python}"
device="${DEVICE:-mps}"
workers="${WORKERS:-8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

run_theta_module() { local module="$1"; shift; "$py" -B -m "thetabench.$module" "$@"; }
check_theta_ui() {
  if [[ "${SKIP_NODE:-0}" != 1 ]]; then node thetabench/v11/tests/report.cjs "$@"; fi
}

offline_theta() {
  "$py" -B -c 'from thetabench.v10.package import release; release()'
  "$py" -B -m unittest discover -s "thetabench/v11/tests" -v
  run_theta_module v11.verify
  run_theta_module v11.timing
  run_theta_module v11.examples
  run_theta_module v11.trial
  run_theta_module v11.report --check
  check_theta_ui
  "$py" -B review_theta_v11.py
  run_theta_module v11
}

parallel_trees() {
  local target_mod="$1"; shift
  local pids=()
  for ((w=0; w<workers; w++)); do
    run_theta_module "$target_mod" --worker "$w" --workers "$workers" "$@" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}

reproduce_theta() {
  local w="$1"
  local p11="$w/public/v11" ex="$w/public/examples"
  umask 077
  if [[ "${RESUME:-0}" = 1 ]]; then
    [[ -f "$w/.diagnose-study" ]] || { echo 'No matching v1.1 workspace'; exit 2; }
  else
    [[ -n "$w" && "$w" != -* && ! -e "$w" ]] || { echo 'Choose a new directory or set RESUME=1'; exit 2; }
    mkdir -p "$(dirname "$w")"
    mkdir "$w"
    touch "$w/.diagnose-study"
    if [[ -n "${THETA_STUDY_KEY_FILE:-}" ]]; then
      mkdir -p "$w/tb11/judge"
      cp "$THETA_STUDY_KEY_FILE" "$w/tb11/judge/key.json"
    fi
  fi
  parallel_trees v11.trees --public "$p11"
  run_theta_module v11.calibrate --public "$p11" --work "$w/tb11/calibration" --device "$device"
  run_theta_module v11.learn --public "$p11" --work "$w/tb11/learn"
  run_theta_module v11.judge run --public "$p11" --root "$w/tb11/judge" --device "$device"
  run_theta_module v11.verify --public "$p11"
  if [[ ! -f "$p11/timings.json" ]]; then run_theta_module v11.timing write --public "$p11"; fi
  run_theta_module v11.timing verify --public "$p11"
  run_theta_module v11.examples --public "$p11" --examples "$ex" --write
  parallel_trees v11.seasons --root "$w/tb11_seasons" autumn winter
  if [[ ! -f "$p11/trial.json" ]]; then
    run_theta_module v11.trial --rounds autumn winter --root "$w/tb11_seasons" --public "$p11" --dev "$p11" --examples "$ex" --write
  fi
  run_theta_module v11.trial --public "$p11" --dev "$p11" --examples "$ex" --write
  run_theta_module v11.report --v11 "$p11" --examples "$ex" --out "$w/explore.html"
  check_theta_ui "$w/explore.html"
  echo "Completed $w. Share only public/ and explore.html."
}

case "${1:---offline}" in
  --offline) offline_theta ;;
  --status) shift; run_theta_module v11 --status "$@" ;;
  --worker-image) shift; run_theta_module v11.image "$@" ;;
  --audit-local)
    run_theta_module v11.judge audit --device "$device"
    run_theta_module v11.timing audit
    run_theta_module v11.trial --rounds autumn winter
    ;;
  --reproduce) [[ $# = 2 ]] || { echo 'Expected one workspace path'; exit 2; }; reproduce_theta "$2" ;;
  --help|-h) echo 'bash run_bench_v11.sh [--offline | --status [--work DIR] | --worker-image | --audit-local | --reproduce NEW_DIR]' ;;
  *) echo 'See --help'; exit 2 ;;
esac
