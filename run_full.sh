# Full match -> Mode 1 + Mode 2 reels (+ shot types when models/shot_pose.pt and/or models/shot_heads.pt exist). v2.1, 10 Dec 2026.
#   sh run_full.sh "<id>|<video path or file name in the Drive folder>|<OutputName>" ["<id>|...|..." ...]
# The Google Drive app must be running when a Drive file is given. Log: work/run_full.log
# Speed (BRD T-14): TransNetV2 (CPU, ~40 min per 5 h) starts right after decoding and runs while OCR, features
# and graphics OCR (GPU / Neural Engine) work, instead of after them.
cd "$(dirname "$0")"
PY=../.venv/bin/python; FF=$(ls ../.venv/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-* | head -1)
D="${MATCH_DIR:-$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/cricket_replay_matches 2>/dev/null | head -1)}"   # folder of match videos
L=work/run_full.log
dur() { "$FF" -hide_banner -i "$1" 2>&1 | sed -n 's/.*Duration: \([0-9]*\):\([0-9]*\):\([0-9]*\).*/\1 \2 \3/p' | awk '{print $1*3600+$2*60+$3}'; }
gfx() { W=$1; d=$W/gfx_1fps; rm -rf "${d:?}"; mkdir -p $d
  for f in $W/frames/*.jpg; do n=$(basename $f .jpg); [ $(( 10#$n % 2 )) -eq 1 ] && ln -s "$PWD/$f" $d/$n.jpg; done
  tools/ocr $d $W/gfx.jsonl >/dev/null; rm -rf "${d:?}"; }
for spec in "$@"; do
  id=${spec%%|*}; rest=${spec#*|}; f=${rest%%|*}; name=${rest#*|}; W=work/$id; O="../Highlights_Output/$name"; mkdir -p $W "$O"
  echo "$(date +%H:%M) START $id" >> $L
  if [ -f "$f" ]; then src="$f"; else
    want=$(stat -f %z "$D/$f"); for k in 1 2 3; do cp "$D/$f" $W/video.ts; [ "$(stat -f %z $W/video.ts)" = "$want" ] && break; echo "$(date +%H:%M) COPY_RETRY $k" >> $L; sleep 30; done
    [ "$(stat -f %z $W/video.ts)" = "$want" ] || { echo "$(date +%H:%M) COPY_FAILED $id (is the Google Drive app running?)" >> $L; exit 1; }
    src=$W/video.ts; fi
  echo "$(date +%H:%M) COPIED $id" >> $L
  rm -rf "${W:?}/bar" "${W:?}/frames"; mkdir -p $W/bar $W/frames
  "$FF" -hide_banner -v error -hwaccel videotoolbox -i "$src" -filter_complex "[0:v]split=3[a][b][c];[a]fps=1,crop=1920:105:0:945,scale=1920:105[bar];[b]fps=2,scale=384:216[fr];[c]scale=48:27:flags=area[tn]" -map "[bar]" -q:v 3 $W/bar/%06d.jpg -map "[fr]" -q:v 4 $W/frames/%06d.jpg -map "[tn]" -f rawvideo -pix_fmt rgb24 $W/tn_48x27.rgb -map 0:a:0 -ac 1 -ar 16000 $W/audio16k.wav 2>>work/ffmpeg_errors.log
  echo "$(date +%H:%M) DECODED $id: $(ls $W/bar | wc -l | tr -d ' ') of $(dur "$src") s" >> $L
  ( $PY shots_transnet.py $W/tn_48x27.rgb 25 $W/shots.csv --parts 4 --threads 2 > $W/transnet.log 2>&1 && rm -f $W/tn_48x27.rgb; echo "$(date +%H:%M) SHOTS_DONE $id" >> $L ) &
  TN=$!
  tools/ocr $W/bar $W/bar.jsonl >/dev/null && $PY scorebar.py $W/bar.jsonl $W/ 2>&1 | grep -E "final|result:" >> $L
  $PY classify_views.py models/efficientnet_b0.pt $W/frames $W/views.csv >/dev/null
  $PY delivery_model.py feats $W >/dev/null 2>&1; $PY audio_excite.py $W/audio16k.wav $W/audio.csv >/dev/null; gfx $W
  rm -rf "${W:?}/bar" "${W:?}/frames" "${W:?}/audio16k.wav"; echo "$(date +%H:%M) PREP_DONE $id" >> $L
  wait $TN
  $PY rules.py $W --cut extended --cfg configs/round3.json --out $W/clips_extended.csv > $W/rules.log 2>&1
  $PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'.'); import mode2 as M; from pathlib import Path; C,n=M.run_range(Path('$W')); C.to_csv('$W/clips_mode2.csv', index=False); print(len(C),'clips from',n,'ball starts')" > $W/mode2.log 2>&1
  { [ -f models/shot_pose.pt ] || [ -f models/shot_heads.pt ]; } && $PY shot_type.py predict $W "$src" > $W/shot_type.log 2>&1 && cp $W/shot_types.csv "$O/${name}_shot_types.csv"
  $PY render.py "$src" $W/clips_extended.csv "$O/${name}_Mode1_ScoreBar_Highlights.mp4" 2>&1 | grep wrote >> $L
  $PY render.py "$src" $W/clips_mode2.csv "$O/${name}_Mode2_NoScoreBar_Highlights.mp4" 2>&1 | grep wrote >> $L
  cp $W/clips_extended.csv "$O/${name}_clips_mode1.csv"; cp $W/clips_mode2.csv "$O/${name}_clips_mode2.csv"; cp $W/scorebar_events.csv "$O/${name}_scorebar_events.csv"
  touch $W/REELS_DONE; echo "$(date +%H:%M) REELS_DONE $id" >> $L
done
