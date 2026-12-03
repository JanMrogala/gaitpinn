#!/bin/bash
# Download + extract Camargo 2021 subject zips listed in logs/files.tsv (name<TAB>url<TAB>bytes).
# Usage: fetch_camargo.sh <raw_dir> [parallel]
RAW=$1; NPAR=${2:-3}
dl() {
  local n=$1 u=$2 sz=$3; local out=$RAW/zips/$n got s=${n%.zip}
  got=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$got" != "$sz" ]; then
    for try in 1 2 3; do
      curl -sL --retry 3 -C - -o "$out" "$u"; got=$(stat -c %s "$out" 2>/dev/null || echo 0)
      [ "$got" = "$sz" ] && break
      echo "$(date +%T) size mismatch $n got=$got want=$sz try=$try"; rm -f "$out"; sleep 10
    done
    [ "$got" = "$sz" ] && echo "$(date +%T) downloaded $n $got" || { echo "$(date +%T) FAILED $n"; return 1; }
  fi
  if [ ! -f $RAW/extract/$s/.EXTRACTED ]; then
    rm -rf $RAW/extract/$s.tmp; mkdir -p $RAW/extract/$s.tmp
    if unzip -q "$out" -d $RAW/extract/$s.tmp; then
      mv $RAW/extract/$s.tmp $RAW/extract/$s && touch $RAW/extract/$s/.EXTRACTED
      echo "$(date +%T) extracted $s: $(find $RAW/extract/$s -type f | wc -l) files"
    else echo "$(date +%T) UNZIP FAILED $s"; return 1; fi
  fi
}
export -f dl; export RAW
tr '\t' ' ' < $RAW/logs/files.tsv | xargs -P $NPAR -L 1 bash -c 'dl "$0" "$1" "$2"'
echo "$(date +%T) all done: $(ls $RAW/zips/*.zip | wc -l) zips, $(ls -d $RAW/extract/*/.EXTRACTED | wc -l) extracted"
