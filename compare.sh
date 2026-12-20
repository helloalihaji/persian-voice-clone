#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
VOICE_IN="${1:-}"
TEXT_FILE="${2:-$DIR/sample_text.txt}"
REF_TEXT="${3:-}"

if [[ -z "$VOICE_IN" ]]; then
  VOICE_IN="$(find "$DIR/input" -maxdepth 1 -type f \( -iname "*.wav" -o -iname "*.m4a" -o -iname "*.mp3" -o -iname "*.ogg" -o -iname "*.flac" -o -iname "*.aac" \) ! -name "_ref_clean.wav" | head -n 1 || true)"
fi

if [[ -z "$VOICE_IN" || ! -f "$VOICE_IN" ]]; then
  echo "فایل صدای مرجع پیدا نشد!"
  echo "یک فایل ۸ تا ۱۲ ثانیه‌ای از صدات (wav / m4a / mp3) بذار توی:"
  echo "  $DIR/input/"
  echo "و بعد اجرا کن:"
  echo "  ./compare.sh"
  echo "یا مسیر فایل رو مستقیم بده:"
  echo "  ./compare.sh /path/to/my_voice.m4a"
  exit 1
fi

CLEAN_WAV="$DIR/input/_ref_clean.wav"
echo ">>> تبدیل و تمیزکاری صدای مرجع با ffmpeg (24kHz mono, حداکثر ۱۲ ثانیه)..."
ffmpeg -y -hide_banner -loglevel error \
  -i "$VOICE_IN" -t 12 -ac 1 -ar 24000 -c:a pcm_s16le "$CLEAN_WAV"

echo ""
echo "=========================================="
echo "1) تست OmniVoice (MLX — Apple Silicon)"
echo "=========================================="
OMNI_ARGS=(--voice "$CLEAN_WAV" --text-file "$TEXT_FILE" --output "$DIR/outputs/omnivoice.wav")
if [[ -n "$REF_TEXT" ]]; then
  OMNI_ARGS+=(--ref-text "$REF_TEXT")
fi
"$DIR/.venv-omnivoice/bin/python" "$DIR/test_omnivoice.py" "${OMNI_ARGS[@]}"

echo ""
echo "=========================================="
echo "2) تست Chatterbox Persian Expressive V2.5 (MLX)"
echo "=========================================="
"$DIR/.venv-omnivoice/bin/python" "$DIR/test_chatterbox_mlx.py" \
  --voice "$CLEAN_WAV" \
  --text-file "$TEXT_FILE" \
  --output "$DIR/outputs/chatterbox.wav"

echo ""
echo "=========================================="
echo "تموم شد! فایل‌های خروجی:"
echo "  1) $DIR/outputs/omnivoice.wav"
echo "  2) $DIR/outputs/chatterbox.wav"
echo ""
echo "برای گوش دادن مستقیم توی ترمینال:"
echo "  afplay \"$DIR/outputs/omnivoice.wav\""
echo "  afplay \"$DIR/outputs/chatterbox.wav\""
echo "=========================================="
