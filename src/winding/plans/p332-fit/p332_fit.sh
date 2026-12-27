#!/usr/bin/env bash
# p332_fit.sh <P332R|P332RGL>_s<seed>: PHerc0332 z 1820-4450, the height of the team's 51 hand-traced lines, scored by the team's own scorer.
# P332R: my public annotation-free recipe as it is (tracks without the core, normals, the winding model's rays). P332RGL: the same plus our patches, checked and linked.
source ~/Documents/postel/vesuvius_challenge/env.sh; P=$POSTEL; Q=$P/p332; run=$1; arm=${run%_s*}; seed=${run##*_s}
export VILLA=$P/villa WINDCON=$P/windcon_main TEAM_DIR=$Q/team; A=$WINDCON/experiments/annotation_free; C=$A/configs; D=$Q/datasets/$arm; mkdir -p $D $Q/configs
for f in $Q/store_team_s1/dataset/*; do ln -sfn "$(readlink -f $f)" $D/$(basename $f); done; extra=()
case $arm in *GL)
  L=~/Documents/postel/onesheet_fit/p332_patches/linked; ln -sfn $L/patches $D/verified_patches; ln -sfn $L/drawn_control_points.json $D/drawn_control_points.json
  echo '{"input_use_verified_patches": true, "input_use_pcl_drawn_control_points": true, "sample_count_relative_winding_pcls": 500, "loss_weight_unattached_pcl_dt": 0.0, "track_exclusion_radius": 0.0}' > $Q/configs/ours.json; extra=($Q/configs/ours.json) ;;
esac
for s in Va Vb; do python3 $A/compose_overrides.py $Q/configs/${run}_$s.json $C/team_fit_$s.json $C/rays_pair36.json $C/scroll_PHerc0332.json "${extra[@]}" --set z_begin=1820 z_end=4450 optimizer_random_seed=$seed || exit 1; done
echo "$(date '+%F %T') train $run"
bash $A/fit_two_stage.sh $run $D $Q/runs $Q/configs/${run}_Va.json $Q/configs/${run}_Vb.json - "bash $A/score/score332_team.sh {dir}" || exit 1
OMP_NUM_THREADS=4 nice -n 19 bash $A/score/score332_team.sh $Q/runs/${run}_Va > $Q/runs/${run}_Va/score.log 2>&1
tail -3 $Q/runs/$run/score.log; tail -3 $Q/runs/${run}_Va/score.log
python3 - $Q/runs/$run $Q/runs/${run}_Va $P/p139/mw_$run.json <<'PY'
import csv, json, sys
from pathlib import Path
*runs, out = map(Path, sys.argv[1:]); r = {}
for d in runs: r[d.name] = list(csv.DictReader(open(d / f"scores/team_{d.name}.tsv"), delimiter="\t"))
out.write_text(json.dumps(r, indent=1)); print("WORK HXTEST 0332 fit", json.dumps(r)[:400], file=open(Path.home() / "sheets.log", "a"))
PY
