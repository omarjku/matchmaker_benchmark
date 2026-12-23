set -eu
cd "$(dirname "$0")"
F="$PWD"
R="$(cd ../.. && pwd)"
P="$R/.venv-bench/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for action in "$@"; do
    case "$action" in
      opening|starttest|seedfit|seedtest|seedci) file=asst_b_v8_opening.py ;;
      postfit|posttest|postci) file=asst_b_v8_post.py ;;
      raw) file=asst_b_v8_raw.py ;;
      lost) file=asst_b_v8_lost.py ;;
      finalci) file=asst_b_v8_summary.py ;;
      plateaufit|plateautest|plateauci) file=asst_b_v8_plateau.py ;;
      gtfinal|gtci) file=asst_b_v8_oracle.py ;;
      orderbuild|ordercheck|orderci) file=asst_b_v8_order_build.py ;;
      targets) file=asst_b_v8_targets.py ;;
      floors|vienna) file=asst_b_v8_limits.py ;;
      livefit|livetest|liveci) file=asst_b_v8_latest.py ;;
      livebuild|livepackage) file=asst_b_v8_build.py ;;
      smoke|ordersmoke) file=matchmaker_eval/validate_submission.py ;;
      *) file=asst_b_v8_trials.py ;;
    esac
    run_action() {
        if [ "$action" = smoke ] || [ "$action" = ordersmoke ]; then
            folder="$R/experiments/v8_candidate/yoko-kanno-audio"
            if [ "$action" = ordersmoke ]; then folder="$F/asst_b_v8_order/yoko-kanno-audio"; fi
            (cd "$R/code/matchmaker_benchmark" && nice -n 15 "$P" -u "$file" "$folder" --smoke)
        else
            nice -n 15 "$P" -u "$file" "$action"
        fi
    }
    run_action >"asst_b_v8_${action}.log" 2>&1 || { tail -15 "asst_b_v8_${action}.log"; exit 1; }
    printf '%s status: %s %s complete, output asst_b_v8_%s.log\n' "$(date +%H:%M)" "$file" "$action" "$action" >>../team/channel/from_asst_b.md
    tail -3 "asst_b_v8_${action}.log"
done
