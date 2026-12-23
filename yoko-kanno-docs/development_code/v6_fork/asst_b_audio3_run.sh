set -eu
cd "$(dirname "$0")"
P="$PWD/../../.venv-bench/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for action in "$@"; do
    case "$action" in
      build|package) file=asst_b_v8_build.py ;;
      *) file=asst_b_audio3.py ;;
    esac
    nice -n 15 "$P" -u "$file" "$action" >"asst_b_audio3_${action}.log" 2>&1 || { tail -15 "asst_b_audio3_${action}.log"; exit 1; }
    printf '%s status: %s %s complete, output asst_b_audio3_%s.log\n' "$(date +%H:%M)" "$file" "$action" "$action" >>../team/channel/from_asst_b.md
    tail -3 "asst_b_audio3_${action}.log"
done
