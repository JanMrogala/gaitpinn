#!/bin/bash
# G0: download every file of figshare article 22227337 into dimitrov_raw/zips and verify md5 against the API record.
set -u
RAW=/path/to/pinn_feasibility/dimitrov_raw
J=$RAW/figshare_22227337.json
LOG=$RAW/g0_download.log
echo "start $(date -u +%FT%TZ)" > $LOG
python3 -I -B -c '
import json,sys
d=json.load(open(sys.argv[1]))
for f in d["files"]: print(f["name"], f["size"], f["computed_md5"], f["download_url"])
' $J | while read name size md5 url; do
  out=$RAW/zips/$name
  for attempt in 1 2 3; do
    curl -sS -L -m 3600 --retry 3 -o "$out" "$url" && break
    echo "retry $attempt $name" >> $LOG; sleep 10
  done
  got=$(stat -c %s "$out" 2>/dev/null || echo 0)
  sum=$(md5sum "$out" | cut -d' ' -f1)
  if [ "$got" = "$size" ] && { [ -z "$md5" ] || [ "$sum" = "$md5" ]; }; then st=OK; else st=FAIL; fi
  echo "$st $name size=$got/$size md5=$sum/$md5 $(date -u +%T)" >> $LOG
done
echo "end $(date -u +%FT%TZ)" >> $LOG
