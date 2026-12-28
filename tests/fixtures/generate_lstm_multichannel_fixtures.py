#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
"""Generate tiny multichannel LSTM fixtures and their f64 oracle anchors.

Anchor provenance policy (Gate Calibration Policy Rule 6 in
docs/perceptual_validation.md): anchors are produced by the independent NumPy
f64 reference in `tests/fixtures/scripts/validate_oracle_f64.py`, never by the
Rust oracle.

Fixtures (weights are seeded and written verbatim into the .nam JSON, so the
fixtures are self-describing; this script exists to reproduce them exactly):

- lstm_mc1x3.nam: 1 layer, hidden=2, in_channels=1, out_channels=3.
  Non-zero initial hidden/cell states (exercises explicit initial-state load).
- lstm_mc2x2.nam: 2 layers, hidden=3, in_channels=2, out_channels=2.
  Non-zero initial hidden/cell states; exercises interleaved multichannel input
  and layer stacking.

Inputs:
- sweep_256_48k.bin (existing repo fixture, mono f64) for lstm_mc1x3.
- stereo_256_48k.bin (generated here): interleaved stereo, left = sin sweep
  20 Hz..8 kHz log sweep over 256 frames @48 kHz, right = cos of same sweep
  scaled by 0.5.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
ANCHORS = HERE / "f64_anchors"
sys.path.insert(0, str(HERE / "scripts"))
import validate_oracle_f64 as ref  # noqa: E402

def write_nam(path, config, weights):
    doc = {
        "version": "0.7.0",
        "architecture": "LSTM",
        "config": config,
        "weights": [float(w) for w in weights],
        "sample_rate": 48000,
        "metadata": {
            "name": path.stem,
            "modeled_by": "tests/fixtures/generate_lstm_multichannel_fixtures.py",
        },
    }
    path.write_text(json.dumps(doc, indent=2))


def make_mc1x3():
    rng = np.random.default_rng(20261208)
    h, inn, out = 2, 1, 3
    w = rng.standard_normal(4 * h * (inn + h)) * 0.5
    b = rng.standard_normal(4 * h) * 0.25
    hid = rng.standard_normal(h) * 0.5
    cell = rng.standard_normal(h) * 0.5
    head_w = rng.standard_normal(out * h) * 0.5
    head_b = rng.standard_normal(out) * 0.25
    weights = np.concatenate([w, b, hid, cell, head_w, head_b])
    cfg = {
        "input_size": inn,
        "hidden_size": h,
        "num_layers": 1,
        "in_channels": inn,
        "out_channels": out,
    }
    return cfg, weights


def make_mc2x2():
    rng = np.random.default_rng(20261209)
    h, inn, out, layers = 3, 2, 2, 2
    parts = []
    for l in range(layers):
        in_size = inn if l == 0 else h
        parts.append(rng.standard_normal(4 * h * (in_size + h)) * 0.5)
        parts.append(rng.standard_normal(4 * h) * 0.25)
        parts.append(rng.standard_normal(h) * 0.5)  # initial hidden
        parts.append(rng.standard_normal(h) * 0.5)  # initial cell
    parts.append(rng.standard_normal(out * h) * 0.5)
    parts.append(rng.standard_normal(out) * 0.25)
    weights = np.concatenate(parts)
    cfg = {
        "input_size": inn,
        "hidden_size": h,
        "num_layers": layers,
        "in_channels": inn,
        "out_channels": out,
    }
    return cfg, weights


def write_f64_bin(path, data):
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
    with open(path, "wb") as f:
        f.write(struct.pack("<I", arr.size))
        f.write(arr.tobytes())


def read_f64_bin(path):
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<I", raw[:4])
    return np.frombuffer(raw[4:], dtype="<f8").copy()


def main():
    cfg1, w1 = make_mc1x3()
    write_nam(MODELS / "lstm_mc1x3.nam", cfg1, w1)
    cfg2, w2 = make_mc2x2()
    write_nam(MODELS / "lstm_mc2x2.nam", cfg2, w2)

    # Interleaved stereo sweep (256 frames) for the 2-channel fixture.
    n = 256
    t = np.arange(n) / 48000.0
    f0, f1 = 20.0, 8000.0
    k = np.log(f1 / f0) / t[-1]
    phase = 2 * np.pi * f0 * (np.exp(k * t) - 1) / k
    left = np.sin(phase)
    right = 0.5 * np.cos(phase)
    stereo = np.empty(2 * n, dtype=np.float64)
    stereo[0::2] = left
    stereo[1::2] = right
    write_f64_bin(ANCHORS / "stereo_256_48k.bin", stereo)

    model1 = json.loads((MODELS / "lstm_mc1x3.nam").read_text())
    model2 = json.loads((MODELS / "lstm_mc2x2.nam").read_text())
    sweep = read_f64_bin(ANCHORS / "sweep_256_48k.bin")

    out1 = ref.lstm_forward(model1, sweep)
    write_f64_bin(ANCHORS / "lstm_mc1x3_256_f64.bin", out1)
    out2 = ref.lstm_forward(model2, stereo)
    write_f64_bin(ANCHORS / "lstm_mc2x2_256_f64.bin", out2)

    print(f"lstm_mc1x3: weights={len(w1)} out={out1.shape}")
    print(f"lstm_mc2x2: weights={len(w2)} out={out2.shape}")
    print(f"stereo input: {stereo.size} samples")


if __name__ == "__main__":
    main()
