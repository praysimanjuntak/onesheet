#!/usr/bin/env bash
# grow332b.sh COUNT WORKERS: more patches for the PHerc0332 fit with the grower that skips failed starts, then check and link them all. Processor only.
source ~/Documents/postel/vesuvius_challenge/env.sh; export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus CUDA_VISIBLE_DEVICES=; O=~/Documents/postel/onesheet_fit; T=$O/tool21f; G=$O/p332_patches
L=~/Documents/postel/vesuvius_challenge/data/PHerc0332/tracks/PHerc0332_20251211183505_surface_m7_tta_L2_th0.3.dbm; t=$SECONDS
systemd-run --user --scope -q -p MemoryMax=16G nice -n 12 uv run $T/grow_patches.py $L 1820 4450 $G --count $1 --workers $2 > $O/p332.grow.log 2>&1 < /dev/null; r=$?
echo "WORK HXTEST 0332 grown exit $r: $(ls $G/patches | wc -l) patches in $((SECONDS - t)) s $(date +%H:%M)" >> ~/sheets.log; [ $r = 0 ] || exit 1
t=$SECONDS; until [ $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) -ge 22 ]; do sleep 30; done
systemd-run --user --scope -q -p MemoryMax=16G nice -n 8 uv run $T/link_windings.py $G > $O/p332.link.log 2>&1 < /dev/null; r=$?
echo "WORK HXTEST 0332 linked exit $r in $((SECONDS - t)) s: $(grep 'lie on one winding' $O/p332.link.log) $(date +%H:%M)" >> ~/sheets.log
