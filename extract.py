"""Extract 5 ms acoustic features (40-band log2 spectral envelope, F0, voicing, 39-dim MFCC)
from IndicTTS Gujarati parquet shards, run C++ HMM forced alignment, and save training targets.
"""

import io
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.fft import dct, rfft, irfft
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import resample_poly

from g2p import P, V, phrases, phones

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BUILD_DIR = ROOT / "build"

SR = 16000
HOP = 80   # 5 ms
NFFT = 256 # 16 ms

# Exact 40 frequency band centers matching small-tts
BAND_FREQS = np.array(
    [*range(100, 3201, 100), 3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600],
    dtype=np.float64,
)
BIN_FREQS = np.arange(NFFT // 2 + 1) * (SR / NFFT)

# Linear interpolation matrix from 129 FFT bins -> 40 band centers
_B_IDX = np.searchsorted(BIN_FREQS, BAND_FREQS) - 1
_B_IDX = np.clip(_B_IDX, 0, len(BIN_FREQS) - 2)
_B_ALPHA = (BAND_FREQS - BIN_FREQS[_B_IDX]) / (BIN_FREQS[_B_IDX + 1] - BIN_FREQS[_B_IDX])

# Mel filterbank (26 bands) for 13 MFCCs + delta + delta-delta (39 dims for HMM alignment)
def _mel_filterbank(n_mels=26, fmin=60.0, fmax=7800.0):
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((NFFT + 1) * hz / SR).astype(int)
    fb = np.zeros((n_mels, NFFT // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fb[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / (f_c - f_l)
        if f_r > f_c:
            fb[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / (f_r - f_c)
    return fb

MEL_FB = _mel_filterbank()

# Half-sine window matching small-tts
HALF_SINE = np.sin(np.pi * np.arange(NFFT) / NFFT).astype(np.float64)
HANN_WIN = np.hanning(NFFT).astype(np.float64)

_Q = np.arange(NFFT // 2 + 1)

def make_lifter(lo, hi):
    return np.where(_Q <= lo, 1.0, np.where(_Q <= hi, 0.5 * (1 + np.cos(np.pi * (_Q - lo) / (hi - lo))), 0.0))

LIFTER = make_lifter(28, 42)


def load_wav_16k(audio_bytes):
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    # Remove DC & normalize RMS to consistent studio loudness
    y = y - np.mean(y)
    # Trim extreme leading/trailing silence beyond 120ms so HMM doesn't waste frames
    rms = np.sqrt(np.mean(y * y) + 1e-12)
    if rms > 1e-4:
        y = y * (0.11 / rms)
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def extract_features(y, voice="female"):
    """Extract per-5ms-frame:
      spec40: [T, 40] log2 vocal-tract spectral envelope calibrated to small-tts filter_frame
      f0:     [T] Hz (interpolated smoothly across unvoiced regions)
      voiced: [T] float in [0, 1]
      mfcc39: [T, 39] float32 (13 MFCC + delta + delta-delta) for HMM alignment
    """
    n_frames = max(1, (len(y) - NFFT) // HOP + 1)
    idx = np.arange(NFFT)[None, :] + np.arange(n_frames)[:, None] * HOP
    frames = y[idx].astype(np.float64)

    # 1. Power & magnitude spectrum
    win_frames = frames * HANN_WIN[None, :]
    mag = np.abs(rfft(win_frames, n=NFFT, axis=1))  # [T, 129]

    # Calibrate gain to small-tts excitation:
    # In small-tts filter_frame, excitation w has unit power per sample, windowed by half-sine (sum w^2 = 128),
    # and speak() divides by 256**2/80 and multiplies by 1.74.
    # Empirically, raw |rfft(hann*y)| / sqrt(NFFT/2) matches the amplitude gain of filter_frame up to a constant offset.
    # Let's compute exact log2 spectral envelope via cepstral liftering:
    log2_mag = np.log2(mag / 12.3 + 1e-4)  # [T, 129]
    # Real cepstrum via irfft on symmetric log2 spectrum
    cep = irfft(log2_mag, n=NFFT, axis=1)[:, : NFFT // 2 + 1]
    cep_lifted = cep * LIFTER[None, :]
    # Reconstruct smooth log2 envelope at 129 bins
    env_129 = rfft(
        np.concatenate([cep_lifted, cep_lifted[:, -2:0:-1]], axis=1), n=NFFT, axis=1
    ).real[:, : NFFT // 2 + 1]
    # Sample at 40 exact band centers
    spec40 = (
        env_129[:, _B_IDX] * (1.0 - _B_ALPHA[None, :])
        + env_129[:, _B_IDX + 1] * _B_ALPHA[None, :]
    ).astype(np.float32)

    # 2. MFCC (13 + delta + delta-delta) for HMM forced alignment
    power = (mag * mag).astype(np.float32)
    mel_e = np.log(power @ MEL_FB.T + 1e-8)
    mfcc = dct(mel_e, type=2, axis=1, norm="ortho")[:, :13].astype(np.float32)
    # Append log frame energy as c0 replacement or keep c0 (already log energy!)
    # Deltas with width 2
    def delta(feat):
        pad = np.pad(feat, ((2, 2), (0, 0)), mode="edge")
        return (
            -2 * pad[:-4] - pad[1:-3] + pad[3:-1] + 2 * pad[4:]
        ) / 10.0
    d1 = delta(mfcc)
    d2 = delta(d1)
    mfcc39 = np.concatenate([mfcc, d1, d2], axis=1).astype(np.float32)
    # Utterance-level CMVN for clean speaker/channel stability
    mfcc39 = (mfcc39 - mfcc39.mean(axis=0, keepdims=True)) / (mfcc39.std(axis=0, keepdims=True) + 1e-5)

    # 3. Fast vectorized YIN / autocorrelation F0 + voicing (5 ms hop, 32 ms analysis window)
    win_f0 = 512
    pad_y = np.pad(y, (win_f0 // 2, win_f0 // 2), mode="constant")
    centers = np.arange(n_frames) * HOP + NFFT // 2 + win_f0 // 2
    f_idx = centers[:, None] + np.arange(-win_f0 // 2, win_f0 // 2)[None, :]
    f_frames = pad_y[f_idx].astype(np.float64)
    f_frames -= f_frames.mean(axis=1, keepdims=True)

    # Low-frequency vs high-frequency energy for voicing cue
    e_total = np.mean(frames * frames, axis=1) + 1e-10
    e_low = np.mean(power[:, 1:24], axis=1) + 1e-10   # 62..1500 Hz
    e_high = np.mean(power[:, 48:], axis=1) + 1e-10   # 3000..8000 Hz
    lf_ratio = e_low / (e_low + e_high)

    # Autocorrelation via FFT (zero-padded to 1024)
    F = rfft(f_frames, n=1024, axis=1)
    ac = irfft(F * np.conj(F), n=1024, axis=1)
    ac0 = ac[:, 0:1] + 1e-10
    nac = ac[:, :260] / ac0  # lags 0..259 -> down to 62 Hz

    # Speaker F0 lag bounds: female 115..380 Hz (42..140), male 65..235 Hz (68..246)
    lag_lo, lag_hi = (68, 246) if voice == "male" else (42, 140)
    default_f0 = 130.0 if voice == "male" else 210.0
    sub = nac[:, lag_lo:lag_hi]
    best_off = np.argmax(sub, axis=1)
    best_val = sub[np.arange(n_frames), best_off]
    best_lag = best_off + lag_lo

    # Parabolic interpolation around peak
    lags_f = best_lag.astype(np.float64)
    mid = (best_off > 0) & (best_off < (lag_hi - lag_lo - 1))
    bi = np.flatnonzero(mid)
    if len(bi):
        y0 = nac[bi, best_lag[bi] - 1]
        y1 = nac[bi, best_lag[bi]]
        y2 = nac[bi, best_lag[bi] + 1]
        denom = y0 - 2 * y1 + y2
        shift = np.where(np.abs(denom) > 1e-8, 0.5 * (y0 - y2) / denom, 0.0)
        lags_f[bi] += np.clip(shift, -0.5, 0.5)

    raw_f0 = SR / lags_f
    # Energy threshold relative to utterance median speech energy
    e_thresh = max(1e-5, np.percentile(e_total, 80) * 0.015)
    is_voiced = (best_val > 0.42) & (e_total > e_thresh) & (lf_ratio > 0.25)

    # Smooth voicing probability in [0, 1]
    voiced = np.clip((best_val - 0.28) / 0.45, 0.0, 1.0) * (e_total > e_thresh) * np.clip((lf_ratio - 0.15) / 0.35, 0.0, 1.0)
    voiced = gaussian_filter1d(voiced, 1.0).astype(np.float32)

    # Median-filter F0 on voiced frames & interpolate cleanly across unvoiced
    vi = np.flatnonzero(is_voiced)
    if len(vi) >= 5:
        v_f0 = median_filter(raw_f0[vi], size=5)
        f0 = np.interp(np.arange(n_frames), vi, v_f0)
        f0 = gaussian_filter1d(f0, 2.5).astype(np.float32)
    else:
        f0 = np.full(n_frames, default_f0, dtype=np.float32)

    return spec40, f0, voiced, mfcc39


def vocode_resynth(spec40, f0, voiced):
    """Test analysis-resynthesis using the exact small-tts vocoder algorithm!"""
    sys.path.insert(0, "/home/antigravity/small-tts")
    import tts as eng_tts

    z, phase, step = 123, 0.0, 1.0
    w, y = [0j] * 128, [0.0] * 256
    buf = []
    out = bytearray()
    n = len(spec40)
    for idx in range(n):
        f = float(np.clip(f0[idx], 60.0, 380.0))
        v = float(np.clip(voiced[idx], 0.0, 1.0))
        x = spec40[idx].tolist()
        r = 1.0
        buf = (buf + [(f, v, x, r)])[-4:]
        for _ in range(80):
            z = z * 48271 % 2147483647
            w.append((z / 1073741824 - 1) * 1.73205j)
            phase += f / 16000
            if phase >= step:
                phase -= step
                step = 1 + 0.008 * (z / 1073741824 - 1)
                t = phase * 16000 / f
                a = (16000 / f) ** 0.5 * (0.90 + 0.20 * z / 2147483648)
                w[-1] += a * (1 - t)
                w[-2] += a * t
        if len(buf) < 3:
            continue
        _, v0, x0, r0 = buf[-3]
        cur = eng_tts.filter_frame(w, buf[0][2], x0, buf[-2][2], v0)
        for i, a in enumerate(eng_tts.window):
            y[i] += a * cur[-i].real * r0 * 80 / 256**2
        for a in y[:80]:
            a *= 1.74
            a = min(0.995, max(-0.995, a / (1 + 0.18 * a * a)))
            out.extend(int(a * 31700).to_bytes(2, "little", signed=True))
        y = y[80:] + [0.0] * 80
        w = w[80:]
    return bytes(out)


def main():
    import argparse
    global BUILD_DIR, LIFTER

    parser = argparse.ArgumentParser()
    parser.add_argument("max_utts", nargs="?", type=int, default=750)
    parser.add_argument("--voice", choices=["female", "male"], default="female")
    args = parser.parse_args()

    voice = args.voice
    max_utts = args.max_utts
    target_gender = 1 if voice == "male" else 0
    if voice == "male":
        BUILD_DIR = ROOT / "build" / "male"
        LIFTER = make_lifter(36, 52)  # male pitch period ~110-160 samples -> sharper formants
    else:
        BUILD_DIR = ROOT / "build"
        LIFTER = make_lifter(28, 42)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    shards = sorted(DATA_DIR.glob("train-*.parquet"))
    if not shards:
        raise SystemExit("No parquet shards found in data/")

    records = []
    t0 = time.perf_counter()
    for shard in shards:
        if len(records) >= max_utts:
            break
        table = pq.read_table(shard)
        genders = table["gender"].to_pylist()
        texts = table["text"].to_pylist()
        audios = table["audio"].to_pylist()
        for g, text, aud in zip(genders, texts, audios):
            if len(records) >= max_utts:
                break
            if g != target_gender:
                continue
            text = (text or "").strip()
            if not text or len(text) < 12 or len(text) > 220:
                continue
            hmm_tokens = [0]
            token_meta = [None]
            all_phrases = list(phrases(text))
            if not all_phrases:
                continue
            phrase_entries = []
            for p_idx, (ws, punc) in enumerate(all_phrases):
                ps = phones(ws)
                if not ps:
                    continue
                phrase_entries.append((ws, punc, ps))
                prev_w = -1
                for local_i, tup in enumerate(ps):
                    w_idx = tup[7]
                    if prev_w != -1 and w_idx != prev_w:
                        hmm_tokens.append(-1)
                        token_meta.append(None)
                    hmm_tokens.append(tup[0])
                    token_meta.append((len(phrase_entries) - 1, local_i, tup))
                    prev_w = w_idx
                if p_idx < len(all_phrases) - 1:
                    hmm_tokens.append(-1)
                    token_meta.append(None)
            hmm_tokens.append(0)
            token_meta.append(None)

            n_mand_states = sum(3 for tok in hmm_tokens if tok >= 0)
            audio_bytes = aud["bytes"] if isinstance(aud, dict) else aud
            y = load_wav_16k(audio_bytes)
            dur_s = len(y) / SR
            if dur_s < 1.2 or dur_s > 14.0:
                continue
            spec40, f0, voiced, mfcc39 = extract_features(y, voice=voice)
            if len(spec40) < n_mand_states + 15:
                continue

            # Save resynthesis sanity check on first clean utterance
            if len(records) == 0:
                sf.write(BUILD_DIR / "orig_0.wav", y, SR)
                pcm = vocode_resynth(spec40, f0, voiced)
                with open(BUILD_DIR / "resynth_0.wav", "wb") as wf:
                    def u32(v): return v.to_bytes(4, "little")
                    wf.write(
                        b"RIFF" + u32(len(pcm) + 36) + b"WAVEfmt " + u32(16)
                        + b"\x01\0\x01\0" + u32(16000) + u32(32000) + b"\x02\0\x10\0data"
                        + u32(len(pcm)) + pcm
                    )
                print(f"Saved vocoder resynthesis check for utt 0: {text[:80]}")

            records.append({
                "text": text,
                "phrase_entries": phrase_entries,
                "hmm_tokens": hmm_tokens,
                "token_meta": token_meta,
                "spec40": spec40,
                "f0": f0,
                "voiced": voiced,
                "mfcc39": mfcc39,
            })
            if len(records) % 100 == 0:
                print(f"Extracted {len(records)} utts in {time.perf_counter() - t0:.1f}s...", flush=True)

    print(f"Total extracted: {len(records)} utts in {time.perf_counter() - t0:.1f}s")

    # Write binary input for C++ HMM aligner
    in_bin = BUILD_DIR / "align_in.bin"
    out_bin = BUILD_DIR / "align_out.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<4i", len(P), 39, len(records), 16))
        for rec in records:
            T = rec["mfcc39"].shape[0]
            toks = np.array(rec["hmm_tokens"], dtype=np.int32)
            f.write(struct.pack("<2i", T, len(toks)))
            f.write(toks.tobytes())
            f.write(np.ascontiguousarray(rec["mfcc39"], dtype=np.float32).tobytes())

    print("Running C++ HMM forced aligner...", flush=True)
    subprocess.run([str(ROOT / "aligner"), str(in_bin), str(out_bin)], check=True)

    # Read alignments and build training dataset (matching small-tts labels.npz schema!)
    all_phones = []
    all_phrase = []
    all_question = []
    all_duration = []
    all_pitch = []
    all_voiced = []
    all_spectrum = []
    phrase_counter = 0

    with open(out_bin, "rb") as f:
        (n_utts,) = struct.unpack("<i", f.read(4))
        assert n_utts == len(records)
        kept_utts = 0
        lls = []
        parsed = []
        for u in range(n_utts):
            (L,) = struct.unpack("<i", f.read(4))
            starts = np.frombuffer(f.read(L * 4), dtype=np.int32)
            ends = np.frombuffer(f.read(L * 4), dtype=np.int32)
            (ll,) = struct.unpack("<f", f.read(4))
            parsed.append((starts, ends, ll))
            if np.isfinite(ll) and ll > -1e10:
                lls.append(ll)

        ll_cut = np.percentile(lls, 8) if lls else -1e9
        print(f"Alignment log-likelihood median={np.median(lls):.2f}, cutoff(p8)={ll_cut:.2f}")

        for u, (starts, ends, ll) in enumerate(parsed):
            if not np.isfinite(ll) or ll < ll_cut:
                continue
            rec = records[u]
            spec40 = rec["spec40"]
            f0 = rec["f0"]
            voiced = rec["voiced"]
            T = len(spec40)

            # Group aligned tokens by phrase
            by_phrase = {}
            bad = False
            for tok_i, meta in enumerate(rec["token_meta"]):
                if meta is None:
                    continue
                p_idx, local_i, tup = meta
                s, e = int(starts[tok_i]), int(ends[tok_i])
                if s < 0 or e <= s or e > T:
                    bad = True
                    break
                dur = e - s
                if dur > 90:  # corrupted alignment
                    bad = True
                    break
                by_phrase.setdefault(p_idx, []).append((local_i, tup, s, e))
            if bad:
                continue

            kept_utts += 1
            for p_idx, items in sorted(by_phrase.items()):
                ws, punc, ps = rec["phrase_entries"][p_idx]
                if len(items) != len(ps):
                    continue
                items.sort(key=lambda z: z[0])
                is_q = 1.0 if punc == "?" else 0.0
                for _, tup, s, e in items:
                    dur = e - s
                    # Sample 9 relative positions within [s, e) just like small-tts
                    grid = np.clip(
                        (s + dur * np.linspace(0.06, 0.94, 9)).astype(int), s, e - 1
                    )
                    all_phones.append(tup)
                    all_phrase.append(phrase_counter)
                    all_question.append(is_q)
                    all_duration.append(float(dur))
                    all_pitch.append(f0[grid])
                    all_voiced.append(voiced[grid])
                    all_spectrum.append(spec40[grid])
                phrase_counter += 1

    all_phones = np.array(all_phones, dtype=np.float32)
    all_phrase = np.array(all_phrase, dtype=np.int32)
    all_question = np.array(all_question, dtype=np.float32)
    all_duration = np.array(all_duration, dtype=np.float32)
    all_pitch = np.array(all_pitch, dtype=np.float32)
    all_voiced = np.array(all_voiced, dtype=np.float32)
    all_spectrum = np.array(all_spectrum, dtype=np.float32)

    # Print statistics
    v_mask = all_voiced[:, 4] > 0.5
    med_f0 = float(np.median(all_pitch[v_mask, 4])) if v_mask.any() else 210.0
    std_f0 = float(np.std(all_pitch[v_mask, 4])) if v_mask.any() else 25.0
    med_dur = float(np.median(all_duration))
    print(f"Kept {kept_utts}/{n_utts} utts -> {phrase_counter} phrases, {len(all_phones)} phones!")
    print(f"Speaker stats: median F0 = {med_f0:.1f} Hz (std {std_f0:.1f} Hz), median phone dur = {med_dur:.1f} frames ({med_dur*5:.0f} ms)")
    print(f"Spectrum range: p5={np.percentile(all_spectrum, 5):.2f}, p50={np.percentile(all_spectrum, 50):.2f}, p95={np.percentile(all_spectrum, 95):.2f}")

    # Check phoneme coverage
    counts = np.bincount(all_phones[:, 0].astype(int), minlength=len(P))
    missing = [P[i] for i in range(1, len(P)) if counts[i] < 10]
    print(f"Phoneme min count (non-sil): {counts[1:].min()}, rare (<10): {missing}")

    np.savez(
        BUILD_DIR / "labels.npz",
        phones=all_phones,
        phrase=all_phrase,
        question=all_question,
        duration=all_duration,
        pitch=all_pitch,
        voiced=all_voiced,
        spectrum=all_spectrum,
        med_f0=np.array(med_f0, dtype=np.float32),
        std_f0=np.array(std_f0, dtype=np.float32),
        med_dur=np.array(med_dur, dtype=np.float32),
    )
    print("Saved build/labels.npz")


if __name__ == "__main__":
    main()
