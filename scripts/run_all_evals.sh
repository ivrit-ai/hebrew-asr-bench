#!/usr/bin/env bash
# Evaluate every model in a list, one after the other, each in its own process. Run it inside tmux.
#   --models FILE   the list (default: scripts/gpu_models.txt)
#   --dry-run       20 clips per model, in separate folders, so it never counts as a real result
#   --force         run models again from scratch even if their result is already in the bucket. The old result is first
#                   copied to results/<mode>-backup/<name>, and that copy is deleted once the new one is uploaded
#   --no-shutdown   leave the VM running at the end (by default it is shut down)
#   --only a,b      only these models (first column of the list)
#   --precision p   fp16, bf16 or fp32 instead of each engine's own; combine with --only, as some can't change it.
#                   The results get their own folder, <name>-<p>
# A finished model runs again only on datasets that were added or changed since.
# A failed model is logged and the rest continue. Run it again to retry what failed and resume what was interrupted.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh

MODELS_FILE="${MODELS_FILE:-scripts/gpu_models.txt}"
MODEL_TIMEOUT="${MODEL_TIMEOUT:-6h}"   # a hung model must not block the others
NUM_WORKERS="${NUM_WORKERS:-4}"
DEVICE="${DEVICE:-cuda}"
force=0 dry_run=0 shutdown=1 only="" precision=native
while [ $# -gt 0 ]; do
    case "$1" in
        --models) MODELS_FILE="${2:?--models needs a file}"; shift ;;
        --force) force=1 ;;
        --dry-run) dry_run=1 ;;
        --no-shutdown) shutdown=0 ;;
        --only) only=",${2:?--only needs model names},"; shift ;;
        --precision) precision="${2:?--precision needs a value}"; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) die "unknown option $1" ;;
    esac
    shift
done

mode=full; [ $dry_run -eq 0 ] || mode=dry-run
results="$WORK_DIR/results/$mode"
remote="$GCS_ROOT/results/$mode"
backup="$GCS_ROOT/results/$mode-backup"
mkdir -p "$results/logs"
[ -f "$MODELS_FILE" ] || die "no such file: $MODELS_FILE"
[ -f "$WORK_DIR/data/manifest.json" ] || die "no audio in $WORK_DIR/data; run scripts/vm_setup.sh first"
[ -n "${TMUX:-}" ] || log "WARNING: not inside tmux; the run dies if this connection drops"
exec 9> "$WORK_DIR/run.lock"; flock -n 9 || die "another run_all_evals.sh is already running"

if [ -s "$HOME/.hf_token" ]; then HF_TOKEN=$(cat "$HOME/.hf_token"); export HF_TOKEN; fi
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_TELEMETRY=1

retry() {
    local n
    for n in 1 2 3; do
        "$@" && return 0
        sleep $((n * ${RETRY_WAIT:-10}))
    done
    return 1
}

# Find out now, not after hours of work, that the bucket can't be written.
date -u > "$results/logs/started.txt"
retry gcloud storage cp --quiet "$results/logs/started.txt" "$remote/logs/started.txt" || die "cannot write to $remote"

upload() {  # upload <name>: everything, then the metrics file, whose presence marks the model as done
    local dir="$results/$1" ok=0
    if [ -d "$dir" ]; then
        retry gcloud storage rsync --quiet --recursive --exclude='.*_metrics\.json$|.*\.tmp$' "$dir" "$remote/$1" || ok=1
    fi
    if [ -f "$results/logs/$1.log" ]; then
        retry gcloud storage cp --quiet "$results/logs/$1.log" "$remote/logs/$1.log" || ok=1
    fi
    if [ $ok -eq 0 ] && [ -f "$dir/$1_metrics.json" ]; then
        retry gcloud storage cp --quiet "$dir/$1_metrics.json" "$remote/$1/$1_metrics.json" || ok=1
    fi
    [ $ok -eq 0 ] || log "WARNING: upload of $1 failed; the files stay in $dir"
    return $ok
}

in_bucket() { gcloud storage ls "$1" >/dev/null 2>&1; }

any_python=$(ls "$VENV_ROOT"/*/bin/python 2>/dev/null | head -1)
is_current() {  # is_current <metrics file>: does it cover the datasets in $WORK_DIR/data?
    "${any_python:-python3}" scripts/result_is_current.py "$1" "$WORK_DIR/data/manifest.json"
}

set_aside() {  # set_aside <name>: back up a complete result, then unmark it, so that a failed rerun can't pass for done
    local metrics="$1/$1_metrics.json"
    if [ -f "$results/$metrics" ] && ! in_bucket "$remote/$metrics"; then upload "$1" || return 1; fi
    # Without a complete result in the bucket there is nothing to back up. A backup may exist from a rerun that failed: keep it.
    if in_bucket "$remote/$metrics"; then
        # The metrics file last: its presence marks the backup as complete.
        retry gcloud storage rsync --quiet --recursive --exclude='.*_metrics\.json$' "$remote/$1" "$backup/$1" &&
            retry gcloud storage cp --quiet "$remote/$metrics" "$backup/$metrics" &&
            retry gcloud storage rm --quiet "$remote/$metrics" || return 1
    fi
    rm -f "$results/$metrics"
}

drop_backup() {  # drop_backup <name>: only after a complete result was uploaded
    in_bucket "$backup/$1/$1_metrics.json" || return 0
    if retry gcloud storage rm --quiet --recursive "$backup/$1"; then
        log "Deleted the backup of the previous $1 result"
    else
        log "WARNING: could not delete $backup/$1"
    fi
}

done_models=() skipped=() failed=() not_uploaded=()
while read -r name env engine model batch_size _ <&3; do
    case "$name" in ''|'#'*) continue ;; esac
    if [ -n "$only" ] && [[ "$only" != *",$name,"* ]]; then continue; fi
    [ "$precision" = native ] || name="$name-$precision"
    if [ $force -eq 1 ]; then
        if ! set_aside "$name"; then
            log "FAILED $name: could not back up its result, so it was not run again"; failed+=("$name"); continue
        fi
    else
        in_bucket_metrics="$results/logs/$name.bucket.json"
        rm -f "$in_bucket_metrics"
        if [ -f "$results/$name/${name}_metrics.json" ] && is_current "$results/$name/${name}_metrics.json"; then
            in_vm=1
        else
            in_vm=0
        fi
        if gcloud storage cp --quiet "$remote/$name/${name}_metrics.json" "$in_bucket_metrics" >/dev/null 2>&1; then
            if is_current "$in_bucket_metrics"; then
                log "SKIP $name: result already in the bucket"; skipped+=("$name"); continue
            fi
            if [ $in_vm -eq 0 ]; then
                log "UPDATE $name: datasets were added or changed since its result"
                if [ ! -f "$results/$name/run.json" ]; then
                    # Another VM made it: fetch it, so that the finished datasets are reused.
                    mkdir -p "$results/$name"
                    if ! retry gcloud storage rsync --quiet --recursive "$remote/$name" "$results/$name"; then
                        log "FAILED $name: could not download its earlier result"; failed+=("$name"); continue
                    fi
                fi
            fi
        fi
        if [ $in_vm -eq 1 ]; then
            log "SKIP $name: result already on this VM, uploading it"; skipped+=("$name")
            if upload "$name"; then drop_backup "$name"; else not_uploaded+=("$name"); fi
            continue
        fi
    fi

    log "START $name ($model)"
    start=$SECONDS
    args=(--engine "engines/${engine}_engine.py" --model "$model" --name "$name" --batch_size "$batch_size"
        --data_dir "$WORK_DIR/data" --output "$results/$name" --num_workers "$NUM_WORKERS" --precision "$precision" --device "$DEVICE")
    [ $dry_run -eq 0 ] || args+=(--limit 20)
    [ $force -eq 0 ] || args+=(--overwrite)
    library_path="${LD_LIBRARY_PATH:-}"
    [ "$env" != local ] || library_path="$VENV_ROOT/cuda12/nvidia/cublas/lib${library_path:+:$library_path}"

    { echo; echo "=== $(date -u) $name"; } >> "$results/logs/$name.log"
    LD_LIBRARY_PATH="$library_path" timeout --kill-after=60 "$MODEL_TIMEOUT" \
        "$VENV_ROOT/$env/bin/python" scripts/gpu_eval.py "${args[@]}" 2>&1 < /dev/null | tee -a "$results/logs/$name.log"
    code=${PIPESTATUS[0]}
    complete=0
    if [ "$code" -eq 0 ] && [ -f "$results/$name/${name}_metrics.json" ]; then
        complete=1
        log "DONE $name in $(((SECONDS - start) / 60)) min"; done_models+=("$name")
    else
        [ "$code" -ne 124 ] || echo "Stopped after MODEL_TIMEOUT=$MODEL_TIMEOUT" | tee -a "$results/logs/$name.log"
        log "FAILED $name (exit code $code), see $results/logs/$name.log"; failed+=("$name")
        if in_bucket "$backup/$name/${name}_metrics.json"; then
            log "The previous result of $name is kept in $backup/$name; run again without --force to finish the new one"
        fi
    fi
    if ! upload "$name"; then
        not_uploaded+=("$name")
    elif [ $complete -eq 1 ]; then
        drop_backup "$name"
    fi
done 3< "$MODELS_FILE"

if [ -n "$any_python" ] && "$any_python" scripts/aggregate_results.py --source "$remote" --output "$results/comparison"; then
    retry gcloud storage cp --quiet "$results/comparison.md" "$results/comparison.csv" "$remote/"
fi
for file in "$WORK_DIR"/results/packages-*.txt; do
    [ ! -f "$file" ] || retry gcloud storage cp --quiet "$file" "$remote/logs/"
done

{
    echo "done:         ${done_models[*]:-none}"
    echo "skipped:      ${skipped[*]:-none}"
    echo "failed:       ${failed[*]:-none}"
    echo "not uploaded: ${not_uploaded[*]:-none}"
} | tee "$results/logs/summary.txt"
retry gcloud storage cp --quiet "$results/logs/summary.txt" "$remote/logs/summary.txt"

if [ $shutdown -eq 1 ]; then
    log "Shutting down in 60 s (Ctrl-C to cancel). The disk is kept."
    trap 'echo; log "Shutdown cancelled"; exit 0' INT
    sleep "${SHUTDOWN_WAIT:-60}"
    sudo shutdown -h now
fi
[ ${#failed[@]} -eq 0 ] && [ ${#not_uploaded[@]} -eq 0 ]
