#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:-tuned}
case $mode in
  digits|tuned|auto) args=(benchmarks/compare_digits.py);;
  test) args=(-m unittest discover -s tests/integration -v);;
  *) echo 'run.sh [digits|tuned|auto|test]' >&2; exit 2;;
esac
if [[ ! -w /var/run/docker.sock ]]; then
  export KNP_MODE=$mode
  exec sg docker -c 'test -w /var/run/docker.sock && exec ./run.sh "$KNP_MODE"'
fi
exec docker run --rm --pull=never --network none --cpus 1 --user "$(id -u):$(id -g)" \
  -e DIGITS_MODE="$mode" -e KNP_BATCH="${KNP_BATCH:-32}" -e KNP_REFERENCE="${KNP_REFERENCE:-0}" \
  --entrypoint python3 "${KNP_IMAGE:-knp-oneclass:framework}" "${args[@]}"