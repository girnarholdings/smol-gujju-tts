"""Train smol-gujju-tts prosody (H) and acoustic (A, U, O) networks from aligned Gujarati data,
including auxiliary Gujarati phoneme classifiers (ear & segment) and progressive integer quantization.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from g2p import P, V

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
NP = len(P)  # 42


def ids(symbols):
    return np.array([P.index(c) for c in symbols], dtype=np.int32)


def build_prosody_features(data):
    phone, begin, end, stress, last, weak, peak, word = data["phones"].T
    phrase = data["phrase"].astype(np.int32)
    question = data["question"]
    center = phone.astype(np.int32)
    left = np.r_[0, center[:-1]] * (phrase == np.r_[-1, phrase[:-1]])
    right = np.r_[center[1:], 0] * (phrase == np.r_[phrase[1:], -1])
    size = np.bincount(phrase)[phrase]
    rows = np.arange(len(phone))
    pos = rows - np.maximum.accumulate((left == 0) * rows)
    remaining = size - 1 - pos

    context = np.zeros((len(phone), 3 * NP), np.float32)
    context[rows, center] = 1.0
    context[rows, left + NP] = 1.0
    context[rows, right + 2 * NP] = 1.0
    x = np.column_stack(
        (
            context,
            begin,
            end,
            stress,
            last,
            weak,
            peak,
            (word == 0).astype(np.float32),
            pos / np.maximum(1, size) - 0.5,
            1.0 / (1.0 + pos * 0.4),
            1.0 / (1.0 + remaining * 0.4),
            (remaining < 3).astype(np.float32),
            question,
            question / (1.0 + remaining * 0.3),
            np.isin(center, ids(V)).astype(np.float32),
            np.ones(len(phone), np.float32),
        )
    )
    return x.astype(np.float32), (left, center, right)


def build_acoustic_inputs(x, context, duration, med_dur):
    """Build quadratic triphone features at 5 relative positions t in [-0.8, -0.4, 0, 0.4, 0.8]."""
    left, center, right = context
    t = np.arange(-0.8, 0.81, 0.4, dtype=np.float32)
    n = len(center)
    frames = np.zeros((n, 5, 5 * NP + 5), np.float32)
    i = np.arange(n)[:, None]
    j = np.arange(5)[None, :]
    for index, value in [
        (center, 1.0),
        (NP + center, t),
        (2 * NP + center, t * t),
        (3 * NP + left, (1.0 - t) ** 2 / 4.0),
        (4 * NP + right, (1.0 + t) ** 2 / 4.0),
    ]:
        frames[i, j, index[:, None]] = value
    # begin, end, stress are at columns 3*NP .. 3*NP+3 of x
    frames[:, :, -5:-2] = x[:, None, 3 * NP : 3 * NP + 3] * 0.65
    frames[:, :, -2] = np.log2(np.clip(duration[:, None], 4.0, 60.0) / med_dur) * 0.46
    frames[:, :, -1] = 1.0
    return frames


class Optimizer:
    """Adam with progressive random-order snapping onto the integer grid."""

    def __init__(self, params, scales, limit, rng):
        self.params = params
        self.scales = scales
        self.limit = limit
        self.moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        self.order = [rng.permutation(p.size).reshape(p.shape) / p.size for p in params]
        self.free = [np.ones(p.shape, dtype=bool) for p in params]

    def freeze(self, fraction):
        self.free = [rank >= fraction for rank in self.order]
        for p, step, mask in zip(self.params, self.scales, self.free):
            p[~mask] = np.rint(p[~mask] / step) * step

    def update(self, grads, rate, decay):
        for i, (p, g) in enumerate(zip(self.params, grads)):
            m, v = self.moments[i]
            g = g + p * decay
            m *= 0.9
            m += 0.1 * g
            v *= 0.99
            v += 0.01 * g * g
            p -= rate * self.free[i] * m / (1e-6 + np.sqrt(v))
            bound = self.limit * self.scales[i]
            np.clip(p, -bound, bound, out=p)

    def quantize(self):
        return [
            np.clip(np.rint(p / step), -self.limit, self.limit).astype(np.int8)
            for p, step in zip(self.params, self.scales)
        ]


def train_prosody(x, data, med_f0, std_f0, med_dur):
    rng = np.random.default_rng(108)
    pitch = data["pitch"]
    duration = np.clip(data["duration"], 4.0, 60.0)
    voiced = data["voiced"]

    f0_scale = max(16.0, float(std_f0))
    targets = np.stack(
        (
            np.log2(duration / med_dur) * 1.7,
            np.clip((pitch[:, 1:4].mean(1) - med_f0) / f0_scale, -3.5, 3.5),
            np.clip((pitch[:, 5:8].mean(1) - med_f0) / f0_scale, -3.5, 3.5),
        ),
        axis=1,
    ).astype(np.float32)

    w = rng.normal(0, 0.14, (x.shape[1], 18)).astype(np.float32)
    out = rng.normal(0, 0.14, (18, 3)).astype(np.float32)
    opt = Optimizer([w, out], [1.0 / 16.0, 1.0 / 16.0], 31, rng)
    weights = np.array([2.2, 0.75, 0.75], np.float32)

    steps = 8000
    for i in range(steps):
        progress = i / steps
        if i % 100 == 0:
            opt.freeze(max(0.0, 2.0 * progress - 1.0) ** 0.75)
        batch = rng.integers(0, len(x), size=256)
        hidden = np.tanh(x[batch] @ w)
        error = hidden @ out - targets[batch]
        grad = error * weights / np.sqrt(1.0 + error * error * 0.7)
        grad[:, 1:] *= 0.5 + 0.5 * voiced[batch, 4:5]
        back = (grad @ out.T) * (1.0 - hidden * hidden)
        opt.update(
            [x[batch].T @ back / len(batch) * 20.0, hidden.T @ grad / len(batch) * 20.0],
            0.008 * (1.0 - progress) ** 0.65 + 0.0001,
            0.012,
        )
        if (i + 1) % 2000 == 0:
            h_eval = np.tanh(x @ w)
            err = h_eval @ out - targets
            dur_pred = med_dur * 2.0 ** (np.clip(h_eval @ out[:, 0], -3.0, 3.0) / 1.7)
            dur_mae_ms = float(np.mean(np.abs(dur_pred - duration)) * 5.0)
            f0_mae_hz = float(np.mean(np.abs(err[:, 1]) * f0_scale))
            print(f"  prosody step {i+1}/{steps} | dur MAE={dur_mae_ms:.1f}ms | f0 MAE={f0_mae_hz:.1f}Hz", flush=True)

    a, b = opt.quantize()
    return np.vstack((a, b.T))


def train_classifier(X, y, hidden_dim, steps, rng):
    """Train a tiny 1-hidden-layer tanh phoneme classifier on real aligned Gujarati targets."""
    in_dim = X.shape[1]
    w = rng.normal(0, 1.0 / np.sqrt(in_dim), (in_dim, hidden_dim)).astype(np.float32)
    b = np.zeros(hidden_dim, np.float32)
    out = rng.normal(0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, NP)).astype(np.float32)
    bias = np.zeros(NP, np.float32)

    m = [np.zeros_like(p) for p in (w, b, out, bias)]
    v = [np.zeros_like(p) for p in (w, b, out, bias)]
    prob = np.bincount(y, minlength=NP)[y] ** -0.5
    prob = prob / prob.sum()

    for step in range(steps):
        idx = rng.choice(len(X), size=256, p=prob)
        xb = X[idx] + rng.normal(0, 0.12, (256, in_dim)).astype(np.float32)
        yb = y[idx]
        h = np.tanh(xb @ w + b)
        logits = h @ out + bias
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(256), yb] -= 1.0
        p /= 256.0
        g_out = h.T @ p
        g_bias = p.sum(axis=0)
        dh = (p @ out.T) * (1.0 - h * h)
        g_w = xb.T @ dh
        g_b = dh.sum(axis=0)
        lr = 0.008 * (1.0 - step / steps) + 0.0005
        for k, (param, g) in enumerate(zip((w, b, out, bias), (g_w, g_b, g_out, g_bias))):
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.99 * v[k] + 0.01 * g * g
            param -= lr * m[k] / (1e-6 + np.sqrt(v[k]))

    # Evaluate accuracy
    h = np.tanh(X[:4000] @ w + b)
    acc = float((np.argmax(h @ out + bias, axis=1) == y[:4000]).mean())
    print(f"  trained classifier ({in_dim}->{hidden_dim}->{NP}) acc={acc*100:.1f}%", flush=True)

    def gradient(inp, labels, scale=1.0):
        h = np.tanh(inp @ w + b)
        logits = (h @ out + bias) * scale
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(p)), labels] -= 1.0
        return ((p @ out.T) * (1.0 - h * h)) @ w.T

    return gradient


def train_acoustic(x, context, data, med_dur):
    rng = np.random.default_rng(2026)
    center = context[1]
    inputs = build_acoustic_inputs(x, context, data["duration"], med_dur)

    # Targets at 5 relative positions (indices 0, 2, 4, 6, 8 of the 9-point grid)
    spec5 = data["spectrum"][:, ::2, :]  # [N, 5, 40]
    voiced5 = data["voiced"][:, ::2]     # [N, 5]

    # Global per-band mean so outputs are zero-centered for maximum 5-bit dynamic range
    spec_bias = spec5.mean(axis=(0, 1)).astype(np.float32)  # [40]
    targets = np.zeros((len(center), 5, 41), np.float32)
    targets[:, :, 0] = 7.0 * (voiced5 - 0.5)
    targets[:, :, 1:] = spec5 - spec_bias[None, None, :]

    # Train auxiliary Gujarati phoneme classifiers (ear & segment) for perceptual sharpness!
    print("Training auxiliary Gujarati phoneme classifiers...", flush=True)
    frame_grad = train_classifier(
        targets.reshape(-1, 41), np.repeat(center, 5), hidden_dim=64, steps=1800, rng=rng
    )
    phone_grad = train_classifier(
        targets.reshape(-1, 205), center, hidden_dim=80, steps=1800, rng=rng
    )

    # Acoustic MLP: 215 -> 44 -> 40 -> 41, quantized to 5 bits ([-15, 15])
    # Slightly generous scales so network covers full spectral dynamic range cleanly
    scales = np.array([2.4, 1.5, 1.8], np.float32) / 15.0
    in_dim = inputs.shape[2]
    w = rng.normal(0, 0.16, (in_dim, 44)).astype(np.float32)
    u = rng.normal(0, 0.22, (44, 40)).astype(np.float32)
    out = rng.normal(0, 0.22, (40, 41)).astype(np.float32)
    params = [w, u, out]
    opt = Optimizer(params, scales, 15, rng)

    # Inverse-frequency phone sampling so rare consonants (Q, X, G, J, L, etc.) learn cleanly!
    counts = np.bincount(center, minlength=NP)
    prob = np.maximum(1, counts[center]) ** -0.55
    prob = prob / prob.sum()

    steps = 10000
    batch_size = 84
    batches = rng.choice(len(center), size=(steps, batch_size), p=prob)

    band_w = np.ones(41, np.float32)
    band_w[0] = 1.5
    band_w[1:26] = 1.25  # emphasize 100..2500 Hz formant region
    taper = np.array([0.2, 0.65, 1.0, 0.65, 0.2], np.float32)

    t0 = time.perf_counter()
    for i, batch in enumerate(batches):
        progress = i / steps
        if i % 100 == 0:
            # Start freezing onto 5-bit integer grid at 40% progress
            opt.freeze(max(0.0, (progress - 0.40) / 0.60) ** 0.85)
        rate = (0.0045 * (1.0 - progress) ** 0.70 + 0.00015) * (1.0 - 0.3 * ((i % 100) / 100.0))

        xx = inputs[batch].reshape(-1, in_dim)
        yy = targets[batch].reshape(-1, 41)
        labels = center[batch]

        h = np.tanh(xx @ w)
        b = np.tanh(h @ u)
        pred = b @ out
        error = pred - yy

        # Huber-like spectral reconstruction gradient + spectral-slope preservation
        grad = error * band_w / np.sqrt(1.0 + (error / 1.8) ** 2)
        delta = error[:, 2:] - error[:, 1:-1]
        grad[:, 2:] += 0.55 * delta
        grad[:, 1:-1] -= 0.55 * delta

        # Perceptual phoneme-clarity gradient (turn on after initial warm-up)
        if i >= 1200:
            p_strength = min(1.0, (i - 1200) / 1500.0)
            noise = rng.normal(size=pred.shape).astype(np.float32) * 0.12
            fg = frame_grad(pred + noise, np.repeat(labels, 5))
            grad += fg * (taper[None, :] * np.ones((len(labels), 1), np.float32)).reshape(-1, 1) * (1.2 * p_strength)

            seg = pred.reshape(-1, 5, 41) + rng.normal(size=(len(labels), 5, 41)).astype(np.float32) * 0.12
            pg = phone_grad(seg.reshape(-1, 205), labels, 0.75)
            grad += pg.reshape(-1, 41) * (6.0 * p_strength)

        grad /= len(xx) * 0.05  # normalize step scale
        db = (grad @ out.T) * (1.0 - b * b)
        dh = (db @ u.T) * (1.0 - h * h)
        opt.update([xx.T @ dh, h.T @ db, b.T @ grad], rate, 0.008)

        if (i + 1) % 2000 == 0:
            # Evaluate on random 2000-phone slice
            ev = np.arange(0, min(2000, len(center)))
            eh = np.tanh(inputs[ev].reshape(-1, in_dim) @ w)
            eb = np.tanh(eh @ u)
            ep = eb @ out
            spec_mae = float(np.mean(np.abs(ep[:, 1:] - targets[ev].reshape(-1, 41)[:, 1:])))
            v_mae = float(np.mean(np.abs(ep[:, 0] - targets[ev].reshape(-1, 41)[:, 0])) / 7.0)
            print(
                f"  acoustic step {i+1}/{steps} ({time.perf_counter()-t0:.1f}s) | spec MAE={spec_mae:.3f} log2 | voicing MAE={v_mae:.3f}",
                flush=True,
            )

    a, b_w, c_w = opt.quantize()
    return a, b_w.T, c_w.T, spec_bias, scales


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", choices=["female", "male"], default="female")
    args = parser.parse_args()
    build_dir = BUILD / "male" if args.voice == "male" else BUILD

    with np.load(build_dir / "labels.npz") as saved:
        data = dict(saved)
    med_f0 = float(data["med_f0"])
    std_f0 = float(data["std_f0"])
    med_dur = float(data["med_dur"])
    print(f"[{args.voice}] Loaded {len(data['phones'])} aligned Gujarati phones (med_f0={med_f0:.1f}Hz, med_dur={med_dur:.1f}fr)")

    x, context = build_prosody_features(data)
    print("Training prosody network H...", flush=True)
    H = train_prosody(x, data, med_f0, std_f0, med_dur)

    print("Training acoustic network A, U, O...", flush=True)
    A, U, O, spec_bias, scales = train_acoustic(x, context, data, med_dur)

    np.savez(
        build_dir / "weights.npz",
        A=A,
        U=U,
        O=O,
        H=H,
        spec_bias=spec_bias,
        scales=scales,
        med_f0=np.array(med_f0, np.float32),
        std_f0=np.array(max(16.0, std_f0), np.float32),
        med_dur=np.array(med_dur, np.float32),
    )
    total_w = A.size + U.size + O.size + H.size
    print(f"Saved {build_dir / 'weights.npz'} | total weights = {total_w} (A={A.shape}, U={U.shape}, O={O.shape}, H={H.shape})")


if __name__ == "__main__":
    main()
