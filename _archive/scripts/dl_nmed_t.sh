#!/bin/bash
# Robust re-download of truncated/missing NMED-T EEG files with size verification + retry.
A2=/c/EEG_To_Music/aria2dir/aria2-1.37.0-win-64bit-build1/aria2c.exe
PX="http://127.0.0.1:7897"
DP="C:/EEG_To_Music/data/NMED/T/data_processed"
BASE="https://stacks.stanford.edu/file/jn859kj8079"
getsize() {  # $1 = filename -> echo server total bytes
  curl -x $PX -s --max-time 30 -r 0-0 -D - -o /dev/null "$BASE/$1" 2>&1 \
    | grep -i "^content-range:" | tr -d '\r' | sed 's#.*/##'
}
# files to (re)download: 23-30 (21,22 already complete)
for i in 23 24 25 26 27 28 29 30; do
  f="song${i}_Imputed.mat"
  srv=$(getsize "$f")
  echo "=== [$(date +%H:%M:%S)] $f  server=${srv:-?} ==="
  # delete any partial/control file so aria2c downloads fresh
  rm -f "$DP/$f" "$DP/$f.aria2"
  ok=0
  for attempt in $(seq 1 8); do
    "$A2" -x8 -s8 -k1M --all-proxy=$PX --max-tries=20 --retry-wait=5 \
      --connect-timeout=30 --timeout=60 --console-log-level=warn --summary-interval=0 \
      -d "$DP" -o "$f" "$BASE/$f" >/dev/null 2>&1
    loc=$(stat -c %s "$DP/$f" 2>/dev/null || echo 0)
    if [ -n "$srv" ] && [ "$loc" = "$srv" ]; then echo "  $f OK ($loc bytes)"; ok=1; break; fi
    echo "  attempt $attempt: got $loc / $srv — retrying"
    sleep 5
  done
  [ "$ok" = "0" ] && echo "  !!! $f FAILED after retries"
done
echo "=== [$(date +%H:%M:%S)] DONE. Final sizes: ==="
ls -lh "$DP"/song*_Imputed.mat
