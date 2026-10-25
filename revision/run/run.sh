#!/bin/bash
# Run revision scripts one after another (never two at once: WSL is capped at about 16 GB).
#   run.sh quick  glm_refit no_same_game ...    smoke tests: last season, one seed
#   run.sh full   glm_refit no_same_game ...    the real runs
#   run.sh both   glm_refit no_same_game ...    smoke test each script, then its real run only
#                                               if the smoke test exited cleanly
#   run.sh resume no_same_game ...              continue an interrupted real run of the SAME
#                                               script version from its own result file
#   run.sh replicate no_same_game ...           a second, independent run into its own result
#                                               file and prediction store (smoke test first)
# Logs and a one-line status per script go to ~/nba_data/revision/.
# REVISION_ARGS, if set, is passed to the script in every mode (17 Oct; before that, replicate only).
#
# STALLS (added 13 Oct).  calibration.py's smoke test sat for twenty minutes with one busy thread
# and nothing printed; run again unchanged it finished in five.  A hang that comes and goes would
# block everything behind it for as long as nobody is looking, so every run is watched: if its log
# does not grow for STALL seconds (QUICK_STALL for a smoke test) the run is asked where it is
# (SIGUSR1, which stackdump.py turns into a traceback of every thread, written into the log), and
# if nothing more is printed in the next GRACE seconds it is stopped and started again, at most
# RETRIES times.  A real run that is started again continues from its own result file or from the
# stored predictions.  A run that dies on a crash signal (segmentation fault, abort, bus error, or
# a kill by the kernel when memory runs out) is started again in the same way, on the same count
# of retries; one that exits with an error of its own, or is stopped with TERM or INT, is not.
# Stopping a run stops everything it started (a supervisor's worker, data-loader workers), and
# stopping run.sh itself (INT, TERM, HUP) stops the run it is watching: to stop one script and
# let the queue go on, send TERM to that script's python; to stop the queue, stop queue.sh.
# Deploy this file by renaming a copy over the old one, never by writing into it: bash reads a
# script as it goes, and a queue line may be in the middle of running it.
mode="$1"; shift
code="${REVISION_CODE:-/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper/revision}"
out="${REVISION_OUT:-$HOME/nba_data/revision}"
STALL="${STALL:-2400}"; QUICK_STALL="${QUICK_STALL:-900}"; GRACE="${GRACE:-300}"; RETRIES="${RETRIES:-2}"; POLL="${POLL:-20}"
mkdir -p "$out"
cd "$code" || exit 1

note() { echo "$(date +%H:%M:%S) $*" >> "$out/status.txt"; }

# A new run starts a new log, and the old one is kept under old_logs/: how often a script has been
# started, and how far each start got, cannot be counted afterwards from logs that were overwritten.
keep_old_log() {
  if [ -s "$1" ]; then
    mkdir -p "$out/old_logs"
    mv "$1" "$out/old_logs/$(basename "$1").until_$(date +%m%d_%H%M%S)"
  fi
  : > "$1"
}

# every process started by <pid>, deepest first, then <pid> itself
tree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do tree "$c"; done; echo "$1"; }

# stop_run <pid>: TERM the run and everything it started; KILL whatever is left 20 s later
stop_run() {
  local all; all=$(tree "$1")
  kill -TERM $all 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$1" 2>/dev/null || break; sleep 2; done
  kill -KILL $all 2>/dev/null
}

watching=""
trap 'if [ -n "$watching" ]; then stop_run "$watching"; note "run.sh was stopped by a signal and stopped the run it was watching"; fi; exit 130' INT TERM HUP

# watch <seconds of silence allowed> <log> <script.py> [arguments]
# Runs the script with its output appended to the log.  Sets rc (its exit status) and stalled.
watch() {
  local allow="$1" log="$2"; shift 2
  python3 -u "$@" >> "$log" 2>&1 &
  local pid=$! size last_size=-1 last_change asked=0 asked_at=0 now
  watching=$pid
  last_change=$(date +%s); stalled=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL"
    size=$(stat -c %s "$log" 2>/dev/null || echo 0); now=$(date +%s)
    if [ "$size" != "$last_size" ]; then last_size=$size; last_change=$now; asked=0; continue; fi
    [ $((now - last_change)) -le "$allow" ] && continue
    if [ "$asked" = 0 ]; then
      # a script without the hook would be killed by the signal, so it is only stopped, not asked
      if grep -q '^import stackdump' "$1"; then
        echo "=== run.sh $(date +%H:%M:%S): nothing printed for $allow s; asking the run where it is ===" >> "$log"
        kill -USR1 "$pid" 2>/dev/null; sleep 3
      fi
      last_size=$(stat -c %s "$log" 2>/dev/null || echo 0); asked=1; asked_at=$(date +%s)
    elif [ $((now - asked_at)) -gt "$GRACE" ]; then
      echo "=== run.sh $(date +%H:%M:%S): nothing more in $GRACE s; stopping the run ===" >> "$log"
      stalled=1
      stop_run "$pid"
      if kill -0 "$pid" 2>/dev/null; then
        # Survived SIGKILL: stuck in the kernel (10-14; 10-18, when it cost 17 h and then 17 more,
        # because this loop kept asking).  Nothing inside WSL clears it: ask for a WSL restart
        # (wsl_doctor.ps1 on the Windows side acts on the marker) and stop, exit 75.
        echo "=== run.sh $(date +%H:%M:%S): the run survived SIGKILL (state $(awk '{print $3}' /proc/$pid/stat 2>/dev/null)): stuck in the kernel; asking for a WSL restart ===" >> "$log"
        # marker first, and no plain sync: on 10-19 a sync here is the likeliest reason run.sh never
        # reached exit 75 (a wedged kernel can block it forever)
        mkdir -p "$out/done"; echo "$(date +%F_%T) ${label:-run} pid $pid" >> "$out/done/wsl_restart_wanted"
        note "${label:-run} UNKILLABLE: pid $pid survived SIGKILL (stuck in the kernel); WSL restart requested (done/wsl_restart_wanted); run.sh exits 75"
        timeout 10 sync || true
        watching=""
        exit 75
      fi
    fi
  done
  wait "$pid"; rc=$?
  watching=""
}

# attempts <label for status.txt> <seconds of silence allowed> <log> <script.py> [arguments]
attempts() {
  local label="$1" allow="$2" log="$3" n=0; shift 3
  local why
  while :; do
    watch "$allow" "$log" "$@"
    why=""
    if [ "$stalled" = 1 ]; then
      why="STALLED (nothing printed for $allow s): stopped and"
    else
      # 128 + signal number: illegal instruction, abort, bus error, arithmetic, kill, segmentation fault
      case "$rc" in 132|134|135|136|137|139) why="DIED on signal $((rc - 128)):" ;; esac
    fi
    [ -n "$why" ] || return
    if [ "$n" -ge "$RETRIES" ]; then
      note "$label ${why%%:*}, and that was attempt $((n + 1)): given up"
      return
    fi
    n=$((n + 1))
    note "$label $why started again, $n of $RETRIES; where it was is in $(basename "$log")"
  done
}

for s in "$@"; do
  if [ ! -f "$s.py" ]; then
    echo "no such script: $code/$s.py" >&2
    exit 1
  fi
  if [ "$mode" = quick ] || [ "$mode" = both ]; then
    rm -f "$out/${s}_quick.json"
    keep_old_log "$out/${s}_quick.log"
    attempts "quick $s" "$QUICK_STALL" "$out/${s}_quick.log" "$s.py" --quick ${REVISION_ARGS:-}
    note "quick $s exit=$rc"
    if [ "$mode" = both ] && [ $rc -ne 0 ]; then
      note "full $s SKIPPED (smoke test failed)"
      continue
    fi
  fi
  if [ "$mode" = full ] || [ "$mode" = both ]; then
    # a result file from an earlier version of the script must not be resumed from
    [ -f "$out/$s.json" ] && mv "$out/$s.json" "$out/$s.json.$(date +%m%d_%H%M%S).old"
    keep_old_log "$out/$s.log"
    attempts "full $s" "$STALL" "$out/$s.log" "$s.py" ${REVISION_ARGS:-}
    note "full $s exit=$rc"
  fi
  if [ "$mode" = resume ]; then
    attempts "full $s" "$STALL" "$out/$s.log" "$s.py" ${REVISION_ARGS:-}
    note "full $s exit=$rc (resumed)"
  fi
  if [ "$mode" = replicate ]; then
    # A second, independent run of the same fits: the script, told by REVISION_REPLICATE, uses its
    # own result file, log and prediction store (<script>_rep<X>), so that the two runs can be
    # compared bit for bit (compare_replicates.py).  REVISION_ARGS, if set, is passed to the script
    # (no spaces inside an argument).  Smoke test first; the real run continues its own result file
    # if one is there, so the same call serves after a stop of the machine.
    rep="${REVISION_REPLICATE:-B}"; export REVISION_REPLICATE="$rep"
    name="${s}_rep${rep}"
    rm -f "$out/${name}_quick.json"
    keep_old_log "$out/${name}_quick.log"
    attempts "quick $name" "$QUICK_STALL" "$out/${name}_quick.log" "$s.py" --quick ${REVISION_ARGS:-}
    note "quick $name exit=$rc"
    if [ $rc -ne 0 ]; then
      note "full $name SKIPPED (smoke test failed)"
      continue
    fi
    attempts "full $name" "$STALL" "$out/${name}.log" "$s.py" ${REVISION_ARGS:-}
    note "full $name exit=$rc"
  fi
done
# `both` writes at least two status lines per script (smoke test, then real run or SKIPPED)
n=$#; [ "$mode" = both ] && n=$((2 * n))
tail -n "$n" "$out/status.txt"
