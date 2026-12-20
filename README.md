# تست محلی کلون صدا (فارسی) روی Apple Silicon

این پوشه برای مقایسه دو مدل اوپن‌سورس برتر فارسی روی مک شما آماده شده است:

1. **OmniVoice (MLX — Apple Silicon):** بسیار سریع و کم‌مصرف روی مک (`~3–4 GB RAM`)، بالاترین شباهت به صدای اصلی (لایسنس وزن‌ها: `CC-BY-NC`).
2. **Chatterbox Persian Expressive V2.5:** بهترین لحن پادکستی و احساسی فارسی با کنترل `exaggeration` (لایسنس: **MIT — آزاد برای یوتیوب و استفاده تجاری**).

---

## روش استفاده (فقط ۲ قدم)

### قدم ۱: صدای مرجع خودت رو بذار توی پوشه `input/`
یک فایل **۸ تا ۱۲ ثانیه‌ای** تمیز از صدات (با Voice Memos آیفون یا مک، فرمت `.m4a`، `.mp3` یا `.wav` — بدون نویز و موزیک) کپی کن داخل:
```
input/
```

### قدم ۲: اسکریپت مقایسه رو اجرا کن
```bash
./compare.sh
```
یا مسیر فایل صدات رو مستقیم بده:
```bash
./compare.sh /path/to/my_voice.m4a
```

اگر متن فایل مرجع رو هم بنویسی، کیفیت OmniVoice حتی دقیق‌تر هم میشه:
```bash
./compare.sh input/my_voice.m4a sample_text.txt "متن دقیق چیزی که توی فایل ۱۰ ثانیه‌ای گفتی"
```

---

## خروجی‌ها
فایل‌ها داخل `outputs/` ذخیره میشن:
- `outputs/omnivoice.wav`
- `outputs/chatterbox.wav`

برای گوش دادن سریع توی ترمینال:
```bash
afplay outputs/omnivoice.wav
afplay outputs/chatterbox.wav
```

---

## اجرای تکی هر مدل (برای تنظیمات دقیق‌تر)

### OmniVoice (MLX)
```bash
.venv-omnivoice/bin/python test_omnivoice.py \
  --voice input/_ref_clean.wav \
  --text-file sample_text.txt \
  --output outputs/omnivoice.wav \
  --steps 32
```
*(اگر رم خیلی کم بود می‌تونی `--model mlx-community/OmniVoice-8bit` بدی)*

### Chatterbox Persian Expressive V2.5
```bash
.venv-chatterbox/bin/python test_chatterbox.py \
  --voice input/_ref_clean.wav \
  --text-file sample_text.txt \
  --output outputs/chatterbox.wav \
  --exaggeration 0.55
```
**راهنمای `exaggeration` در Chatterbox:**
- `0.35 – 0.42`: رسمی / خبری / کتاب صوتی
- `0.50 – 0.60`: پادکست طبیعی و محاوره‌ای (پیشنهادی)
- `0.62 – 0.70`: پرانرژی / هیجانی / یوتیوبی
