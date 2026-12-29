# smol-gujju-tts

Offline Gujarati text-to-speech in a single **~20 KiB** Python file — including the voice weights. **Zero imports.**

Ships with both a **female** voice ([`smol_gujju_tts.py`](smol_gujju_tts.py)) and a **male** voice ([`smol_gujju_tts_male.py`](smol_gujju_tts_male.py)), each ~20 KiB standalone with zero dependencies.

Inspired by [rockyfellr/small-tts](https://github.com/rockyfellr/small-tts) and trained from scratch on studio Gujarati speech from [`SPRINGLab/IndicTTS_Gujarati`](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Gujarati) (IIT Madras SPRING Lab).

## Quick start

Works on both **Gujarati script** and **romanized Gujlish** with standard Python 3 (no packages, no internet):

```sh
# Female voice (writes gujju_voice.wav)
echo 'કેમ છો? મજામાં? આજે હવામાન બહુ સરસ છે.' | python3 smol_gujju_tts.py
echo 'Mane bauj ungh aave chhe, Ghare Kyare pohchisu?' | python3 smol_gujju_tts.py

# Male voice (writes gujju_male_voice.wav)
echo 'Kem Cho Mota Bhai' | python3 smol_gujju_tts_male.py
echo 'ચાલો, ગરમાગરમ ચા અને ગાંઠિયા ખાવા જઈએ!' | python3 smol_gujju_tts_male.py
```

From Python (`speak()` returns raw 16 kHz mono signed 16-bit little-endian PCM):

```python
import smol_gujju_tts as female_tts
import smol_gujju_tts_male as male_tts

pcm_f = female_tts.speak("નમસ્તે, હું વીસ કિલોબાઇટનું ગુજરાતી વોઇસ મોડેલ છું.")
pcm_m = male_tts.speak("Kem Cho Mota Bhai")
```

Listen to generated samples in [`samples/`](samples/).

## How it works

1. **Gujarati G2P:** 42-phoneme inventory covering Gujarati vowels, aspirates (`ખ, ઘ, છ, ઝ, ઠ, ઢ, થ, ધ, ફ, ભ`), retroflexes (`ટ, ઠ, ડ, ઢ, ણ, ળ`), right-to-left medial schwa deletion, homorganic anusvara resolution, Gujarati/ASCII digits, and a romanized Gujlish fallback.
2. **Two tiny quantized networks per voice (15,452 weights total):**
   - **Prosody net (`H`, `144×18`, 6-bit integers):** Predicts per-phoneme duration and pitch targets from triphone context + phrase/punctuation features.
   - **Acoustic net (`A, U, O`, `215→44→40→41`, 5-bit integers):** Predicts voicing and 40 log₂ spectral envelope bands every 5 ms using a quadratic triphone coarticulation basis.
3. **Zero-import runtime:** All 15,452 weights are compressed with a 14-line base-92 rANS entropy decoder. Synthesis uses a hand-rolled 256-point radix-2 FFT, minimum-phase cepstral filtering, and complex-channel mixed pulse/noise excitation at **4–5× realtime** on CPU.

## Rebuilding / Retraining from scratch

Training requires Python 3.12, `g++` (OpenMP), and `numpy`, `scipy`, `pyarrow`, `soundfile`:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
g++ -O3 -march=native -fopenmp -o aligner aligner.cpp

# Female voice (shards 7, 8)
python download.py 7 8
python extract.py 1000 --voice female
python train.py --voice female
python pack.py --voice female

# Male voice (shards 19, 20)
python download.py 19 20
python extract.py 1000 --voice male
python train.py --voice male
python pack.py --voice male

python3 -m unittest discover -p "test_*.py" -v
```

## Credits & Attribution

- Architecture & vocoder recipe inspired by [rockyfellr/small-tts](https://github.com/rockyfellr/small-tts).
- Training audio sourced from [`SPRINGLab/IndicTTS_Gujarati`](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Gujarati) (IIT Madras SPRING Lab / IndicTTS).
