#!/usr/bin/env bash
# Two workers (one per GPU) transcribe sessions as their audio lands. A mkdir lock per session
# keeps workers from taking the same file; the transcriber skips sessions already done.
ROOT=/home/luigi/meeting-summarizer
worker() {
  local gpu=$1
  cd /home/luigi/vibevoice
  while true; do
    local did=0
    for f in $ROOT/data/audio/ivod_*.m4a; do
      [ -e "$f" ] || continue
      case "$f" in *.part.m4a) continue ;; esac
      local stem=$(basename "$f" .m4a)
      [ -e "$ROOT/data/transcripts/$stem.chunks.json" ] && continue
      mkdir "$ROOT/data/transcripts/.lock_$stem" 2>/dev/null || continue
      CUDA_VISIBLE_DEVICES=$gpu PYTORCH_ALLOC_CONF=expandable_segments:True \
        /home/luigi/.venvs/vibevoice/bin/python $ROOT/data/transcribe_vibevoice.py \
        --files "$f" --out-dir $ROOT/data/transcripts --device cuda:0 2>&1 \
        | grep -vE "Warning|warn|tokenizer class|torch_dtype|Loading checkpoint|optimum" | sed "s/^/[gpu$gpu] /"
      rmdir "$ROOT/data/transcripts/.lock_$stem"
      did=1
    done
    if [ $did -eq 0 ]; then
      pgrep -f "[d]ata/fetch_audio.py" >/dev/null || break
      sleep 30
    fi
  done
  echo "[gpu$gpu] worker done"
}
mkdir -p $ROOT/data/transcripts
rmdir $ROOT/data/transcripts/.lock_* 2>/dev/null
worker 0 & worker 1 & wait
echo "watcher done"
