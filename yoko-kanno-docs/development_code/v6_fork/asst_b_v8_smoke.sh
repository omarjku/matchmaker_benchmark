set -eu
cd "$(dirname "$0")"
dir=../../code/matchmaker_benchmark/results/smoke/yoko-kanno-audio
backup=$(mktemp -d ../v6_fork/asst_b_v8_smoke.XXXXXX)
if [ -d "$dir" ]; then mv "$dir" "$backup/before"; fi
restore() {
    if [ -d "$dir" ]; then mv "$dir" "$backup/after"; fi
    if [ -d "$backup/before" ]; then mv "$backup/before" "$dir"; fi
}
trap restore EXIT
bash asst_b_v8_run.sh "${1:-smoke}"
cp "$dir/1.json" asst_b_v8_${1:-smoke}_metrics.json
