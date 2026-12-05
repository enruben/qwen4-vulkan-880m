#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
python3 prof_decode.py configs/q4-base.json 300 > logs/decprof-base-fuse2.txt 2>&1; head -1 logs/decprof-base-fuse2.txt
grep -E "^\s*(CPY|GATED_DELTA|GDN)" logs/q4-base-decprof.server.log | tail -3
echo QUEUE_DONE
