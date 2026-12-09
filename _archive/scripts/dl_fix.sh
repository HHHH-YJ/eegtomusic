#!/bin/bash
# Fix the 3 stuck files (song23,24,25): delete INSIDE retry loop, more splits.
A2=/c/EEG_To_Music/aria2dir/aria2-1.37.0-win-64bit-build1/aria2c.exe
PX="http://127.0.0.1:7897"
DP="C:/EEG_To_Music/data/NMED/T/data_processed"
BASE="https://stacks.stanford.edu/file/jn859kj8079"
getsize() { curl -x $PX -s --max-time 30 -r 0-0 -D - -o /dev/null "$BASE/$1" 2>&1 | grep -i "^content-range:" | tr -d '\r' | sed 's#.*/##'; }
for i in 23 24 25; do
  f="song${i}_Imputed.mat"
  srv=$(getsize "$f")
  echo "=== [$(date +%H:%M:%S)] $f server=${srv:-?} ==="
  for attempt in $(seq 1 12); do
    rm -f "$DP/$f" "$DP/$f.aria2"   # KEY: delete inside loop so each retry is fresh
    "$A2" -x16 -s16 -k1M --all-proxy=$PX --max-tries=30 --retry-wait=5 \
      --connect-timeout=30 --timeout=60 --console-log-level=warn --summary-interval=0 \
      -d "$DP" -o "$f" "$BASE/$f" >/dev/null 2>&1
    loc=$(stat -c %s "$DP/$f" 2>/dev/null || echo 0)
    if [ -n "$srv" ] && [ "$loc" = "$srv" ]; then echo "  $f OK ($loc) after $attempt attempt(s)"; break; fi
    echo "  attempt $attempt: $loc / $srv"
    sleep 3
  done
done
echo "=== DONE ==="; ls -lh "$DP"/song{23,24,25}_Imputed.mat
