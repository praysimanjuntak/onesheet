#!/usr/bin/env bash
# prep332.sh: inputs of the PHerc0332 window fits, from the public November recipe (windcon main, experiments/annotation_free). Processor only.
source ~/Documents/postel/vesuvius_challenge/env.sh; export CUDA_VISIBLE_DEVICES=; P=$POSTEL; Q=$P/p332; mkdir -p $Q; cd $Q || exit 1; set -x
[ -d $P/windcon_main/.git ] || { rm -rf $P/windcon_main; git clone -q --depth 1 https://github.com/praysimanjuntak/windcon $P/windcon_main; }; ln -sfn $P/windcon/.venv $P/windcon_main/.venv
export VILLA=$P/villa WINDCON=$P/windcon_main TEAM_DIR=$Q/team; A=$WINDCON/experiments/annotation_free
T=PHerc0332_whole_scroll_ray_store.tar; [ -f $T ] || curl -fLs -O https://github.com/praysimanjuntak/windcon/releases/download/annotation-free-0332/$T
echo "07e2a6231eeffcc5008b5962a26de08908bfc9f53af85ab00bdcf5c6a8958b0b  $T" | sha256sum -c || exit 1
[ -d store_team_s1 ] || { mkdir -p store_team_s1 && tar xf $T --strip-components=1 -C store_team_s1; }
nice -n 10 bash $A/score/fetch_team_scorer.sh $TEAM_DIR; echo "scorer $?"
nice -n 10 bash $A/dataset_from_store.sh $P/data/PHerc0332 $Q/store_team_s1; echo "dataset $?"
set +x; ls -la store_team_s1 store_team_s1/dataset; du -sh $Q; echo "WORK HXTEST 0332 inputs ready $(date +%H:%M)" >> ~/sheets.log
