#!/bin/bash
# The revision queue, third form (17 Oct).  queue.sh hands over to this file; queue_supervisor.ps1
# starts queue.sh again whenever the WSL machine stops, so this file may be started any number of
# times.  Finished items are skipped (done/<tag>); an item that failed twice is left alone.
#
# WHAT IT RUNS: every model rerun the referees' comments need, each as TWO independent copies
# compared bit for bit (a number is quoted only when two fits agree; a third breaks a tie).
# Order is what the response letter needs first:
#   1. no_same_game on the EPISODE label (R1-M7 primary estimate, R2-M1), the six claim-bearing
#      models, copy 1 then copy 2
#   2. no_same_game on the RAW label, same six models on all 145 / pre-game 35: copy 2 (copy 1
#      exists from 13 Oct)
#   3. third fits of CB-long (not bit-reproducible on this machine) on the main contrasts
#   4. feature_tiers (R1-M5), robustness (R2-M3, R1-M10), baseline_regularisation (R1-M8,
#      R2 minor 3): copy 1 each, then copy 2 each
#   5. glm_refit copy 2 (R2-M2a; copy 1 exists), calibration third fit (R1-M7; copies 1 and 2
#      differ)
#   6. the remaining no_same_game models on both labels (Flat-MLP, GAT, METIC, XGBoost, EBBS),
#      copy 1 then copy 2
# A copy-2 step for a script that does not read REVISION_REPLICATE is refused (it would resume
# from copy 1's file and fit nothing): the queue notes it and goes on.
out="${REVISION_OUT:-$HOME/nba_data/revision}"
code="${REVISION_CODE:-/mnt/c/Users/Mithran/Desktop/Claude_Projects/NBA_Game_Scraper/revision}"
run="${REVISION_RUN:-$out/run.sh}"
CORE="BPNet-Linear,BPNet-MLP,BPNet-PLR,CB-long,LogisticRegression,CatBoost-perBP"
REST="Flat-MLP,BPNet-GAT,METIC-style,XGBoost,EBBS-anat"
mkdir -p "$out/done"
note() { echo "$(date +%H:%M:%S) $*" >> "$out/status.txt"; }

exec 9> "$out/queue.lock"
if ! flock -n 9; then
  note "queue: another queue (or a run it left behind) holds queue.lock; waiting for it"
  flock 9 || note "queue: could not take queue.lock; going on without it"
fi

missing=""
[ -f "$run" ] || missing="$missing $run"
for s in no_same_game no_same_game_ep episode_label feature_tiers robustness baseline_regularisation glm_refit calibration compare_replicates; do
  [ -f "$code/$s.py" ] || missing="$missing $code/$s.py"
done
if [ -n "$missing" ]; then note "queue3: cannot start, missing:$missing"; exit 1; fi

failed_twice() { [ -f "$out/done/$1.failed" ] && [ "$(wc -l < "$out/done/$1.failed")" -ge 2 ]; }
ok_since() { tail -n +$(($1 + 1)) "$out/status.txt" | grep -Eq "^[0-9]{2}:[0-9]{2}:[0-9]{2} full $2 exit=0( \(resumed\))?$"; }
stopped() {
  if [ "$1" -eq 130 ]; then note "queue3: $2 was stopped by a signal; no marker; the queue stops here"; exit 130; fi
  if [ "$1" -eq 75 ]; then note "queue3: $2 has a run stuck in the kernel; no marker; the queue stops for a WSL restart"; exit 75; fi
}

# first <tag> <script> [script arguments]: copy 1.  Continues the script's own result file when it
# parses (a copy that parses is kept as .good and restored if a stop cuts the file short).
first() {
  local tag="$1" s="$2" before rc; shift 2
  if [ -f "$out/done/$tag" ]; then note "queue3: $tag finished earlier, skipped"; return 0; fi
  if failed_twice "$tag"; then note "queue3: $tag did not finish twice before; left unfinished"; return 1; fi
  before=$(wc -l < "$out/status.txt")
  export REVISION_ARGS="$*"
  if [ -f "$out/$s.json" ]; then
    if python3 -c "import json, sys; json.load(open(sys.argv[1]))" "$out/$s.json" 2> /dev/null; then
      cp "$out/$s.json" "$out/$s.json.good"
    elif [ -f "$out/$s.json.good" ]; then
      note "queue3: $s.json does not parse (cut short by a stop?); restored from its last good copy"
      mv "$out/$s.json" "$out/$s.json.unreadable_$(date +%m%d_%H%M%S)"; cp "$out/$s.json.good" "$out/$s.json"
    else
      note "queue3: $s.json does not parse and has no good copy; set aside"
      mv "$out/$s.json" "$out/$s.json.unreadable_$(date +%m%d_%H%M%S)"
    fi
  fi
  if [ -f "$out/$s.json" ]; then bash "$run" resume "$s"; rc=$?; else bash "$run" both "$s"; rc=$?; fi
  unset REVISION_ARGS
  stopped "$rc" "$tag"
  if ok_since "$before" "$s"; then sync; touch "$out/done/$tag"; return 0; fi
  date +%F_%T >> "$out/done/$tag.failed"
  note "queue3: $tag did NOT finish (no 'full $s exit=0' line from this call); no marker"
  return 1
}

# copy <tag> <letter> <script> <partial: yes|no> [script arguments]: an independent copy into
# <script>_rep<letter>, then compared with copy 1 (and, for C, with copy B too).
copy() {
  local tag="$1" rep="$2" s="$3" partial="$4" name before rc v1 v2 p=""; shift 4
  name="${s}_rep${rep}"
  [ "$partial" = yes ] && p="--partial"
  if [ -f "$out/done/$tag" ]; then note "queue3: $tag finished earlier, skipped"; return 0; fi
  if failed_twice "$tag"; then note "queue3: $tag did not finish twice before; left unfinished"; return 1; fi
  if ! grep -q "REVISION_REPLICATE" "$code/$s.py"; then note "queue3: $tag REFUSED: $s.py does not read REVISION_REPLICATE"; return 1; fi
  if [ ! -f "$out/$s.json" ]; then note "queue3: $tag: no copy 1 of $s to compare with; skipped"; return 1; fi
  before=$(wc -l < "$out/status.txt")
  REVISION_REPLICATE="$rep" REVISION_ARGS="$*" bash "$run" replicate "$s"; rc=$?
  stopped "$rc" "$tag"
  if ok_since "$before" "$name"; then
    ( cd "$code" && python3 compare_replicates.py "$s" "$out/$s.json" "$out/predictions/$s" "$out/$name.json" "$out/predictions/$name" \
        "$out/replicate_compare_$tag.json" $p ) > "$out/replicate_compare_$tag.txt" 2>&1
    v1="$(grep '^VERDICT' "$out/replicate_compare_$tag.txt" | cut -c10-150)"
    if [ "$rep" = C ] && [ -f "$out/${s}_repB.json" ]; then
      ( cd "$code" && python3 compare_replicates.py "$s" "$out/${s}_repB.json" "$out/predictions/${s}_repB" "$out/$name.json" "$out/predictions/$name" \
          "$out/replicate_compare_$tag.second_against_third.json" --partial ) > "$out/replicate_compare_$tag.second_against_third.txt" 2>&1
      v2=" | second against third: $(grep '^VERDICT' "$out/replicate_compare_$tag.second_against_third.txt" | cut -c10-120)"
    fi
    note "COPY $tag: first against $name: $v1${v2:-} [replicate_compare_$tag*.txt]"
    sync; touch "$out/done/$tag"; return 0
  fi
  date +%F_%T >> "$out/done/$tag.failed"
  note "queue3: $tag did NOT finish (no 'full $name exit=0' line from this call); no marker"
  return 1
}

note "queue (third form) started; markers present: $(ls "$out/done" 2>/dev/null | tr '\n' ' ')"

# 1. episode label, six claim-bearing models
first ep.core no_same_game_ep --only "$CORE"
copy  ep.core.repB B no_same_game_ep yes --only "$CORE"
# 2. raw label, copy 2 of the main table (copy 1 from 13 Oct; repB already holds the finalists'
#    lagged / wrong-player / frozen arms, so this continues it)
copy  raw.core.repB B no_same_game yes --only "$CORE" --sets all_145,pre-game_35
# 3. CB-long third fits on the contrasts the letter quotes
copy  ep.cblong.repC C no_same_game_ep yes --only CB-long --sets all_145,pre-game_35
copy  raw.cblong_pregame.repC C no_same_game yes --only CB-long --sets pre-game_35
# 4. the other referee scripts: copy 1 each, then copy 2 each
first feature_tiers.first feature_tiers
first robustness.first robustness
# 4a. (added 10-20) the injury site's leak-free refit, asked for by Mithran through the visualization
#     session (NBA injury data visualization project [b61f57]). Its scripts write only to ~/nba_data and
#     the site repo's staging dirs (public_smoke, public_refit), never public/. Each command has a one-hour
#     timeout so a hang cannot hold up the revision; a failure is noted and the queue goes on.
vis_step() {
  local tag="$1" cmd="$2" rc
  if [ -f "$out/done/$tag" ]; then note "queue3: $tag finished earlier, skipped"; return 0; fi
  if failed_twice "$tag"; then note "queue3: $tag did not finish twice before; left unfinished"; return 1; fi
  ( cd /mnt/c/Users/Mithran/Documents/GitHub/injury-data-vis/scripts && timeout 3600 bash -c "$cmd" ); rc=$?
  stopped "$rc" "$tag"
  if [ "$rc" -eq 0 ]; then sync; touch "$out/done/$tag"; note "queue3: $tag exit=0"; return 0; fi
  date +%F_%T >> "$out/done/$tag.failed"; note "queue3: $tag exit=$rc (124 = timed out); no marker"; return 1
}
vis_step vis.smoke 'python3 build_models_v3.py --smoke --features pregame --label episode30 --threads 12 > /home/mithrangan/nba_data/smoke_pregame_ep30.log 2>&1'
vis_step vis.refit 'FEATURES=pregame LABEL=episode30 BT_TAG=_pregame_ep30 CB_THREADS=12 python3 refit_availability.py > /home/mithrangan/nba_data/refit_pregame_ep30.log 2>&1'
vis_step vis.refit.repB 'FEATURES=pregame LABEL=episode30 BT_TAG=_pregame_ep30_repB CB_THREADS=12 python3 refit_availability.py > /home/mithrangan/nba_data/refit_pregame_ep30_repB.log 2>&1'
vis_step vis.refit.pregame 'FEATURES=pregame LABEL=record BT_TAG=_pregame CB_THREADS=12 python3 refit_availability.py > /home/mithrangan/nba_data/refit_pregame.log 2>&1'
vis_step vis.refit.ep30 'FEATURES=all LABEL=episode30 BT_TAG=_ep30 CB_THREADS=12 python3 refit_availability.py > /home/mithrangan/nba_data/refit_ep30.log 2>&1'
if [ -f "$out/done/vis.smoke" ] && [ -f "$out/done/vis.refit" ]; then
  vis_step vis.build 'python3 build_models_v3.py --features pregame --label episode30 --threads 12 --pub public_refit --shrink-weights /home/mithrangan/nba_data/vis_models_refit/refit_summary_pregame_ep30.json > /home/mithrangan/nba_data/vis_models_2526_pregame_episode30.log 2>&1'
else
  note "queue3: vis.build not started (needs vis.smoke and vis.refit)"
fi
first baseline_regularisation.first baseline_regularisation
# 4b. (added 10-20) the GLM on the 35 pre-game columns, both labels: coefficient table, tests and
#     held-out effect sizes for the model a GLM-first paper shows (Adam's list; R2-M2, R1-M9).
#     Deterministic Newton fits, no CatBoost; copy 2 checks the machine.
first glm_pregame.first glm_pregame
copy  glm_pregame.repB B glm_pregame no
copy  feature_tiers.repB B feature_tiers no
copy  robustness.repB B robustness no
copy  baseline_regularisation.repB B baseline_regularisation no
# 5. copy 2 of glm_refit; third copy of calibration
copy  glm_refit.repB B glm_refit no
# 5a. (added 10-21) recency by delay band, raw against episode label: whether "recency vanishes on
#     the episode label" is the merge rule or a finding (the GLM-first lead section depends on it)
first recency_check.first recency_check
copy  recency_check.repB B recency_check no
# 5b. (added 10-19) the episode label for the tier table and for calibration and decision curves
first feature_tiers_ep.first feature_tiers_ep
copy  feature_tiers_ep.repB B feature_tiers_ep no
first calibration_ep.first calibration_ep
copy  calibration_ep.repB B calibration_ep no
# (moved 10-20) third copy of calibration, after the episode-label work a GLM-first revision needs
copy  calibration.repC C calibration no
# 5c. (added 10-19) partial pooling between full sharing and per-site slopes (Referee 2, 2c)
first partial_pooling.first partial_pooling
copy  partial_pooling.repB B partial_pooling no
# 6. the remaining models, both labels
first raw.rest no_same_game --only "$REST"
first ep.rest no_same_game_ep --only "$REST"
copy  raw.rest.repB B no_same_game yes --only "$REST" --sets all_145,pre-game_35
copy  ep.rest.repB B no_same_game_ep yes --only "$REST"


# 7. (added 10-22) D6: every fit again on the copy-forward-corrected labels (labels AND history inputs from
#    revision/d6/injuries_derived_d6.csv, d6_labels.py): the GLM and its arms, the delay bands, and
#    BPNet-Linear and CB-long on pre-game inputs, both labels, two copies each.  d6_compare.py reads them.
first glm_pregame_d6.first glm_pregame_d6
copy  glm_pregame_d6.repB B glm_pregame_d6 no
first recency_check_d6.first recency_check_d6
copy  recency_check_d6.repB B recency_check_d6 no
first d6.core no_same_game_d6 --only BPNet-Linear,CB-long --sets pre-game_35
# 7a. (added 10-22) the other bound: only the 704 re-attributions applied, unattributable rows keep v1
first glm_pregame_d6keep.first glm_pregame_d6keep
copy  glm_pregame_d6keep.repB B glm_pregame_d6keep no
first recency_check_d6keep.first recency_check_d6keep
copy  recency_check_d6keep.repB B recency_check_d6keep no
first d6.ep.core no_same_game_ep_d6 --only BPNet-Linear,CB-long --sets pre-game_35
# 7b. (added 10-22) BPNet-Linear and CB-long on the keep bound, both labels, two copies
first d6keep.core no_same_game_d6keep --only BPNet-Linear,CB-long --sets pre-game_35
first d6keep.ep.core no_same_game_ep_d6keep --only BPNet-Linear,CB-long --sets pre-game_35
copy  d6keep.core.repB B no_same_game_d6keep no --only BPNet-Linear,CB-long --sets pre-game_35
copy  d6keep.ep.core.repB B no_same_game_ep_d6keep no --only BPNet-Linear,CB-long --sets pre-game_35
copy  d6.core.repB B no_same_game_d6 no --only BPNet-Linear,CB-long --sets pre-game_35
copy  d6.ep.core.repB B no_same_game_ep_d6 no --only BPNet-Linear,CB-long --sets pre-game_35


# 8. (added 10-23) Mithran's decision: the corrected (keep-bound) labels are the paper's primary labels.
#    The remaining core models on pre-game inputs first, both labels, two copies each.
first d6keep.core4 no_same_game_d6keep --only BPNet-MLP,BPNet-PLR,LogisticRegression,CatBoost-perBP --sets pre-game_35
first d6keep.ep.core4 no_same_game_ep_d6keep --only BPNet-MLP,BPNet-PLR,LogisticRegression,CatBoost-perBP --sets pre-game_35
copy  d6keep.core4.repB B no_same_game_d6keep yes --only BPNet-MLP,BPNet-PLR,LogisticRegression,CatBoost-perBP --sets pre-game_35
copy  d6keep.ep.core4.repB B no_same_game_ep_d6keep yes --only BPNet-MLP,BPNet-PLR,LogisticRegression,CatBoost-perBP --sets pre-game_35
# 9. (added 10-23) the rest of the primary analysis on the corrected labels, most needed first
first calibration_d6keep.first calibration_d6keep
# 9a. (added 10-23) paired intervals for each model minus BPNet-Linear, from stored predictions (no refits)
first paired_intervals.first paired_intervals_d6keep
copy  paired_intervals.repB B paired_intervals_d6keep no
first calibration_ep_d6keep.first calibration_ep_d6keep
first partial_pooling_d6keep.first partial_pooling_d6keep
copy  calibration_d6keep.repB B calibration_d6keep no
copy  calibration_ep_d6keep.repB B calibration_ep_d6keep no
copy  partial_pooling_d6keep.repB B partial_pooling_d6keep no
first feature_tiers_d6keep.first feature_tiers_d6keep
first feature_tiers_ep_d6keep.first feature_tiers_ep_d6keep
first baseline_regularisation_d6keep_pregame.first baseline_regularisation_d6keep_pregame
copy  feature_tiers_d6keep.repB B feature_tiers_d6keep no
copy  feature_tiers_ep_d6keep.repB B feature_tiers_ep_d6keep no
copy  baseline_regularisation_d6keep_pregame.repB B baseline_regularisation_d6keep_pregame no
# 10. (added 10-23, Mithran) the rest on the corrected labels, most important first:
#     robustness (Table 6, pre-game inputs), the leak check (all 145 and the wrong-player control),
#     the GLM refit with the 145-column group test, the all-145 column for the other core models,
#     then the five extra models.  Two copies each.
first robustness_d6keep_pregame.first robustness_d6keep_pregame
copy  robustness_d6keep_pregame.repB B robustness_d6keep_pregame no
first d6keep.leak no_same_game_d6keep --only BPNet-Linear,BPNet-MLP,CB-long --sets all_145,wrong-player_145
first d6keep.ep.leak no_same_game_ep_d6keep --only BPNet-Linear,BPNet-MLP,CB-long --sets all_145,wrong-player_145
copy  d6keep.leak.repB B no_same_game_d6keep yes --only BPNet-Linear,BPNet-MLP,CB-long --sets all_145,wrong-player_145
copy  d6keep.ep.leak.repB B no_same_game_ep_d6keep yes --only BPNet-Linear,BPNet-MLP,CB-long --sets all_145,wrong-player_145
first glm_refit_d6keep.first glm_refit_d6keep
copy  glm_refit_d6keep.repB B glm_refit_d6keep no
# 10a. (added 10-24) both per-site baselines were tuned to the edge of their grids: extend the grids
first baseline_cext.first baseline_regularisation_d6keep_pregame_cext
copy  baseline_cext.repB B baseline_regularisation_d6keep_pregame_cext no
first d6keep.all145 no_same_game_d6keep --only BPNet-PLR,LogisticRegression,CatBoost-perBP --sets all_145
first d6keep.ep.all145 no_same_game_ep_d6keep --only BPNet-PLR,LogisticRegression,CatBoost-perBP --sets all_145
copy  d6keep.all145.repB B no_same_game_d6keep yes --only BPNet-PLR,LogisticRegression,CatBoost-perBP --sets all_145
copy  d6keep.ep.all145.repB B no_same_game_ep_d6keep yes --only BPNet-PLR,LogisticRegression,CatBoost-perBP --sets all_145
# (10-24, Mithran) the five extra models split in two.  The CPU ones (XGBoost, EBBS-anat) run here first.
#   The neural ones (Flat-MLP, BPNet-GAT, METIC-style) go to a Colab A100 at the same time, both copies there;
#   the restnn items below are the local fallback, removed once Colab's two copies agree.
first d6keep.restcpu no_same_game_d6keep --only XGBoost,EBBS-anat --sets pre-game_35,all_145
first d6keep.ep.restcpu no_same_game_ep_d6keep --only XGBoost,EBBS-anat --sets pre-game_35,all_145
copy  d6keep.restcpu.repB B no_same_game_d6keep yes --only XGBoost,EBBS-anat --sets pre-game_35,all_145
copy  d6keep.ep.restcpu.repB B no_same_game_ep_d6keep yes --only XGBoost,EBBS-anat --sets pre-game_35,all_145
first d6keep.restnn no_same_game_d6keep --only Flat-MLP,BPNet-GAT,METIC-style --sets pre-game_35,all_145
first d6keep.ep.restnn no_same_game_ep_d6keep --only Flat-MLP,BPNet-GAT,METIC-style --sets pre-game_35,all_145
copy  d6keep.restnn.repB B no_same_game_d6keep yes --only Flat-MLP,BPNet-GAT,METIC-style --sets pre-game_35,all_145
copy  d6keep.ep.restnn.repB B no_same_game_ep_d6keep yes --only Flat-MLP,BPNet-GAT,METIC-style --sets pre-game_35,all_145

ITEMS="ep.core ep.core.repB raw.core.repB ep.cblong.repC raw.cblong_pregame.repC feature_tiers.first robustness.first baseline_regularisation.first feature_tiers.repB robustness.repB baseline_regularisation.repB glm_refit.repB calibration.repC feature_tiers_ep.first feature_tiers_ep.repB calibration_ep.first calibration_ep.repB partial_pooling.first partial_pooling.repB raw.rest ep.rest raw.rest.repB ep.rest.repB glm_pregame_d6.first glm_pregame_d6.repB recency_check_d6.first recency_check_d6.repB d6.core d6.ep.core d6.core.repB d6.ep.core.repB glm_pregame_d6keep.first glm_pregame_d6keep.repB recency_check_d6keep.first recency_check_d6keep.repB d6keep.core d6keep.ep.core d6keep.core.repB d6keep.ep.core.repB d6keep.core4 d6keep.ep.core4 d6keep.core4.repB d6keep.ep.core4.repB calibration_d6keep.first calibration_ep_d6keep.first partial_pooling_d6keep.first calibration_d6keep.repB calibration_ep_d6keep.repB partial_pooling_d6keep.repB feature_tiers_d6keep.first feature_tiers_ep_d6keep.first baseline_regularisation_d6keep_pregame.first feature_tiers_d6keep.repB feature_tiers_ep_d6keep.repB baseline_regularisation_d6keep_pregame.repB robustness_d6keep_pregame.first robustness_d6keep_pregame.repB d6keep.leak d6keep.ep.leak d6keep.leak.repB d6keep.ep.leak.repB glm_refit_d6keep.first glm_refit_d6keep.repB d6keep.all145 d6keep.ep.all145 d6keep.all145.repB d6keep.ep.all145.repB d6keep.restcpu d6keep.ep.restcpu d6keep.restcpu.repB d6keep.ep.restcpu.repB d6keep.restnn d6keep.ep.restnn d6keep.restnn.repB d6keep.ep.restnn.repB paired_intervals.first paired_intervals.repB baseline_cext.first baseline_cext.repB"
left=""; for t in $ITEMS; do [ -f "$out/done/$t" ] || left="$left $t"; done
if [ -z "$left" ]; then sync; touch "$out/done/queue_finished"; note "queue3 finished"; exit 0; fi
note "queue3 reached its end with these NOT finished:$left"
retry=""; for x in $left; do failed_twice "$x" || retry="$retry $x"; done
if [ -z "$retry" ]; then sync; touch "$out/done/queue_finished"; note "queue3 finished (the unfinished items above failed twice each)"; fi
exit 1
