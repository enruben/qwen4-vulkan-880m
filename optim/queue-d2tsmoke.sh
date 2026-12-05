#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
python3 prof_decode.py configs/q4-mtp1-d2t32.json 300 > logs/decprof-d2t32.txt 2>&1
grep -E "vocab trim|error|Error|failed" logs/q4-mtp1-d2t32-decprof.server.log | head -5
echo "QUEUE_DONE d2tsmoke"
