# smol-gujju-tts

Offline Gujarati text-to-speech in a single **~20 KiB** Python file — including the voice weights. **Zero imports.**

Inspired by [rockyfellr/small-tts](https://github.com/rockyfellr/small-tts) and trained from scratch on studio Gujarati speech from [`SPRINGLab/IndicTTS_Gujarati`](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Gujarati) (IIT Madras SPRING Lab).

## Quick start

Works on both **Gujarati script** and **romanized Gujlish** with standard Python 3 (no packages, no internet):

```sh
echo 'કેમ છો? મજામાં? આજે હવામાન બહુ સરસ છે.' | python3 smol_gujju_tts.py
echo 'Mane bauj ungh aave chhe, Ghare Kyare pohchisu?' | python3 smol_gujju_tts.py
echo 'Kem Cho Mota Bhai' | python3 smol_gujju_tts.py
```

Writes `gujju_voice.wav` (16 kHz mono signed 16-bit PCM). From Python:

```python
import smol_gujju_tts as tts
pcm = tts.speak("નમસ્તે, હું વીસ કિલોબાઇટનું ગુજરાતી વોઇસ મોડેલ છું.")
```

Listen to generated samples in [`samples/`](samples/).

## How it works

1. **Gujarati G2P:** 42-phoneme inventory covering Gujarati vowels, aspirates (`ખ, ઘ, છ, ઝ, ઠ, ઢ, થ, ધ, ફ, ભ`), retroflexes (`ટ, ઠ, ડ, ઢ, ણ, ળ`), right-to-left medial schwa deletion, homorganic anusvara resolution, Gujarati/ASCII digits, and a romanized Gujlish fallback.
2. **Two tiny quantized networks (15,452 weights total):**
   - **Prosody net (`H`, `144×18`, 6-bit integers):** Predicts per-phoneme duration and pitch targets from triphone context + phrase/punctuation features.
   - **Acoustic net (`A, U, O`, `215→44→40→41`, 5-bit integers):** Predicts voicing and 40 log₂ spectral envelope bands every 5 ms using a quadratic triphone coarticulation basis.
3. **Zero-import runtime:** All 15,452 weights are compressed with a 14-line base-92 rANS entropy decoder. Synthesis uses a hand-rolled 256-point radix-2 FFT, minimum-phase cepstral filtering, and complex-channel mixed pulse/noise excitation at **4–5× realtime** on CPU.

## Rebuilding / Retraining from scratch

Training requires Python 3.12, `g++` (OpenMP), and `numpy`, `scipy`, `pyarrow`, `soundfile`:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
g++ -O3 -march=native -fopenmp -o aligner aligner.cpp

python download.py 7 8     # Downloads 2 female studio shards from SPRINGLab/IndicTTS_Gujarati
python extract.py 1000     # Extracts 5 ms features & runs 16-iter C++ HMM forced alignment
python train.py            # Trains H + A/U/O + auxiliary phoneme classifiers with grid snapping
python pack.py             # Packs quantized matrices with base-92 rANS into smol_gujju_tts.py
python3 -m unittest discover -p "test_*.py" -v
```

## Credits & Attribution

- Architecture & vocoder recipe inspired by [rockyfellr/small-tts](https://github.com/rockyfellr/small-tts).
- Training audio sourced from [`SPRINGLab/IndicTTS_Gujarati`](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Gujarati) (IIT Madras SPRING Lab / IndicTTS).
