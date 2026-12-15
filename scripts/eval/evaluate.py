#!/usr/bin/env python3
"""Perceptual quality evaluation harness for pomaac vs reference encoders.

Combines:
  1. Google Zimtohrli perceptual distance & MOS (at 48 kHz, when `zimtohrli` is installed).
  2. Multi-resolution Bark-band Log-Spectral Distance (LSD) — long 2048-pt tonal window
     and short 256-pt transient/pre-echo window.
  3. Cross-correlation delay-aligned Segmental SNR (SegSNR) and sample-offset verification.
  4. Optional PEAQ Basic ODG hook (when `gstpeaq` is available on PATH).
  5. Encoded bitrate & file-size delta tracking when comparing encoded streams.

Examples:
  uv run --project scripts/eval python scripts/eval/evaluate.py --self-test
  uv run --project scripts/eval python scripts/eval/evaluate.py \\
      --orig original.wav --ref ref_decoded.wav --cand cand_decoded.wav
  uv run --project scripts/eval python scripts/eval/evaluate.py \\
      --corpus-dir /path/to/corpus \\
      --ref-dir /path/to/ref_enc --cand-dir /path/to/cand_enc
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

try:
    import zimtohrli  # type: ignore[import-not-found]

    HAS_ZIMTOHRLI = True
except ImportError:
    zimtohrli = None
    HAS_ZIMTOHRLI = False


ZIMTOHRLI_SR = 48_000
AUDIO_EXTS = {".wav", ".flac", ".m4a", ".aac", ".mp4", ".aiff", ".aif"}


@dataclass
class TrackMetrics:
    name: str
    sample_rate: int
    channels: int
    duration_s: float
    delay_offset_samples: int
    seg_snr_db: float
    bark_lsd_long_db: float
    bark_lsd_short_db: float
    zimtohrli_distance: float | None
    zimtohrli_mos: float | None
    peaq_odg: float | None
    encoded_bytes: int | None = None
    bitrate_kbps: float | None = None


def hz_to_bark(freq_hz: np.ndarray) -> np.ndarray:
    """Traunmueller / Zwicker Bark scale approximation."""
    return 13.0 * np.arctan(0.00076 * freq_hz) + 3.5 * np.arctan((freq_hz / 7500.0) ** 2)


def find_ffmpeg(explicit: str | None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() else None
    return shutil.which("ffmpeg")


def load_audio(path: Path, ffmpeg_bin: str | None = None) -> tuple[np.ndarray, int]:
    """Load audio as float64 array of shape (samples, channels). Uses ffmpeg for M4A/AAC."""
    ext = path.suffix.lower()
    if ext in {".wav", ".flac", ".aiff", ".aif"}:
        data, sr = sf.read(str(path), dtype="float64", always_2d=True)
        return data, int(sr)

    if not ffmpeg_bin:
        raise RuntimeError(
            f"Cannot decode '{path.name}' without ffmpeg; pass --ffmpeg or decode to WAV first."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-c:a",
            "pcm_f64le",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        data, sr = sf.read(str(tmp_path), dtype="float64", always_2d=True)
        return data, int(sr)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    g = math.gcd(src_sr, dst_sr)
    up = dst_sr // g
    down = src_sr // g
    return signal.resample_poly(audio, up, down, axis=0)


def align_signals(orig: np.ndarray, test: np.ndarray, max_lag: int = 4096) -> tuple[np.ndarray, np.ndarray, int]:
    """Align `test` to `orig` by maximizing normalized mono cross-correlation."""
    min_len = min(orig.shape[0], test.shape[0])
    if min_len < 64:
        return orig[:min_len], test[:min_len], 0

    probe_len = min(min_len, 48_000 * 4)
    a = np.mean(orig[:probe_len], axis=1)
    b = np.mean(test[:probe_len], axis=1)
    a = a - np.mean(a)
    b = b - np.mean(b)

    if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
        return orig[:min_len], test[:min_len], 0

    corr = signal.correlate(b, a, mode="full", method="fft")
    lags = signal.correlation_lags(len(b), len(a), mode="full")
    mask = np.abs(lags) <= min(max_lag, probe_len // 2)
    valid_lags = lags[mask]
    valid_corr = corr[mask]
    best_lag = int(valid_lags[int(np.argmax(valid_corr))])

    if best_lag > 0:
        test_aligned = test[best_lag:]
        orig_aligned = orig
    elif best_lag < 0:
        orig_aligned = orig[-best_lag:]
        test_aligned = test
    else:
        orig_aligned = orig
        test_aligned = test

    common = min(orig_aligned.shape[0], test_aligned.shape[0])
    return orig_aligned[:common], test_aligned[:common], best_lag


def compute_seg_snr(orig: np.ndarray, test: np.ndarray, frame_len: int = 1024) -> float:
    """Compute clipped Segmental SNR (dB) over active frames."""
    n_frames = orig.shape[0] // frame_len
    if n_frames == 0:
        return 0.0

    snrs: list[float] = []
    eps = 1e-12
    for i in range(n_frames):
        s = orig[i * frame_len : (i + 1) * frame_len]
        e = s - test[i * frame_len : (i + 1) * frame_len]
        sig_p = float(np.mean(s * s))
        if sig_p < 1e-9:
            continue
        err_p = float(np.mean(e * e)) + eps
        snr = 10.0 * math.log10(sig_p / err_p)
        snrs.append(min(max(snr, -10.0), 80.0))
    return float(np.mean(snrs)) if snrs else 0.0


def compute_bark_lsd(orig: np.ndarray, test: np.ndarray, sr: int, n_fft: int) -> float:
    """Compute Bark-band Log-Spectral Distance (dB) at the given FFT resolution."""
    hop = n_fft // 2
    if orig.shape[0] < n_fft:
        return 0.0

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    barks = hz_to_bark(freqs)
    n_bands = 24
    band_edges = np.linspace(0.0, float(hz_to_bark(np.array([min(sr * 0.5, 20_000.0)]))[0]), n_bands + 1)

    band_masks = [
        (barks >= band_edges[b]) & (barks < band_edges[b + 1])
        for b in range(n_bands)
    ]
    active_masks = [m for m in band_masks if np.any(m)]

    window = np.hanning(n_fft)
    eps = 1e-12
    channel_lsds: list[float] = []

    for ch in range(min(orig.shape[1], test.shape[1])):
        _, _, z_orig = signal.stft(orig[:, ch], fs=sr, window=window, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, z_test = signal.stft(test[:, ch], fs=sr, window=window, nperseg=n_fft, noverlap=n_fft - hop)
        p_orig = np.abs(z_orig) ** 2
        p_test = np.abs(z_test) ** 2

        band_diffs_sq = []
        for mask in active_masks:
            e_o = np.mean(p_orig[mask, :], axis=0) + eps
            e_t = np.mean(p_test[mask, :], axis=0) + eps
            diff_db = 10.0 * np.log10(e_o) - 10.0 * np.log10(e_t)
            band_diffs_sq.append(diff_db ** 2)

        frame_lsd = np.sqrt(np.mean(np.stack(band_diffs_sq, axis=0), axis=0))
        channel_lsds.append(float(np.mean(frame_lsd)))

    return float(np.mean(channel_lsds)) if channel_lsds else 0.0


def compute_zimtohrli(orig: np.ndarray, test: np.ndarray, sr: int) -> tuple[float | None, float | None]:
    """Compute Google Zimtohrli perceptual distance & MOS (averaged across channels)."""
    if not HAS_ZIMTOHRLI or zimtohrli is None:
        return None, None

    orig_48 = resample_audio(orig, sr, ZIMTOHRLI_SR).astype(np.float32)
    test_48 = resample_audio(test, sr, ZIMTOHRLI_SR).astype(np.float32)
    common = min(orig_48.shape[0], test_48.shape[0])
    orig_48 = orig_48[:common]
    test_48 = test_48[:common]

    dists: list[float] = []
    for ch in range(min(orig_48.shape[1], test_48.shape[1])):
        if hasattr(zimtohrli, "compare_audio_arrays"):
            d = float(zimtohrli.compare_audio_arrays(orig_48[:, ch], test_48[:, ch], ZIMTOHRLI_SR))
        elif hasattr(zimtohrli, "Pyohrli"):
            metric = zimtohrli.Pyohrli()
            d = float(metric.distance(orig_48[:, ch], test_48[:, ch]))
        else:
            return None, None
        dists.append(d)

    if not dists:
        return None, None
    mean_dist = float(np.mean(dists))
    mos: float | None = None
    if hasattr(zimtohrli, "zimtohrli_distance_to_mos"):
        mos = float(zimtohrli.zimtohrli_distance_to_mos(mean_dist))
    elif hasattr(zimtohrli, "mos_from_zimtohrli"):
        mos = float(zimtohrli.mos_from_zimtohrli(mean_dist))
    return mean_dist, mos


def compute_peaq_odg(orig: np.ndarray, test: np.ndarray, sr: int) -> float | None:
    """Optional PEAQ Basic ODG hook using `gstpeaq` if present on PATH."""
    peaq_bin = shutil.which("peaq")
    if not peaq_bin:
        return None

    with tempfile.TemporaryDirectory() as tmp_dir:
        ref_wav = Path(tmp_dir) / "ref.wav"
        tst_wav = Path(tmp_dir) / "tst.wav"
        sf.write(str(ref_wav), orig, sr, subtype="PCM_16")
        sf.write(str(tst_wav), test, sr, subtype="PCM_16")
        proc = subprocess.run([peaq_bin, "--basic", str(ref_wav), str(tst_wav)], capture_output=True, text=True)
        for line in (proc.stdout + "\n" + proc.stderr).splitlines():
            if "Objective Difference Grade:" in line:
                try:
                    return float(line.split(":")[-1].strip())
                except ValueError:
                    return None
    return None


def evaluate_pair(
    name: str,
    orig: np.ndarray,
    orig_sr: int,
    test: np.ndarray,
    test_sr: int,
    encoded_path: Path | None = None,
) -> TrackMetrics:
    if test_sr != orig_sr:
        test = resample_audio(test, test_sr, orig_sr)

    orig_aligned, test_aligned, offset = align_signals(orig, test)
    duration_s = orig_aligned.shape[0] / float(orig_sr)

    seg_snr = compute_seg_snr(orig_aligned, test_aligned)
    lsd_long = compute_bark_lsd(orig_aligned, test_aligned, orig_sr, n_fft=2048)
    lsd_short = compute_bark_lsd(orig_aligned, test_aligned, orig_sr, n_fft=256)
    z_dist, z_mos = compute_zimtohrli(orig_aligned, test_aligned, orig_sr)
    peaq = compute_peaq_odg(orig_aligned, test_aligned, orig_sr)

    enc_bytes: int | None = None
    bitrate_kbps: float | None = None
    if encoded_path is not None and encoded_path.exists():
        enc_bytes = encoded_path.stat().st_size
        if duration_s > 0.0:
            bitrate_kbps = (enc_bytes * 8.0) / (duration_s * 1000.0)

    return TrackMetrics(
        name=name,
        sample_rate=orig_sr,
        channels=orig_aligned.shape[1],
        duration_s=round(duration_s, 3),
        delay_offset_samples=offset,
        seg_snr_db=round(seg_snr, 3),
        bark_lsd_long_db=round(lsd_long, 4),
        bark_lsd_short_db=round(lsd_short, 4),
        zimtohrli_distance=round(z_dist, 6) if z_dist is not None else None,
        zimtohrli_mos=round(z_mos, 4) if z_mos is not None else None,
        peaq_odg=round(peaq, 4) if peaq is not None else None,
        encoded_bytes=enc_bytes,
        bitrate_kbps=round(bitrate_kbps, 2) if bitrate_kbps is not None else None,
    )


def run_self_test() -> int:
    sr = 44_100
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr

    # Synthetic stereo music-like probe: harmonic chord + periodic sharp transient
    left = 0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t)
    right = 0.25 * np.sin(2.0 * np.pi * 554.37 * t) + 0.15 * np.sin(2.0 * np.pi * 1760.0 * t)
    for click_pos in (12_000, 38_000, 64_000):
        env = np.exp(-np.arange(512) / 32.0)
        burst = 0.35 * env * np.sin(2.0 * np.pi * 6000.0 * np.arange(512) / sr)
        left[click_pos : click_pos + 512] += burst
        right[click_pos : click_pos + 512] += burst
    orig = np.stack([left, right], axis=1)

    # 1. Exact copy shifted by 2112 samples (standard AAC priming delay)
    shifted = np.vstack([np.zeros((2112, 2), dtype=np.float64), orig[:-2112]])
    m_exact = evaluate_pair("self-test-exact-shifted", orig, sr, shifted, sr)

    # 2. Lightly quantized / noisy candidate (-40 dB noise floor)
    rng = np.random.default_rng(42)
    degraded = orig + rng.normal(0.0, 0.002, size=orig.shape)
    m_deg = evaluate_pair("self-test-noisy", orig, sr, degraded, sr)

    assert m_exact.delay_offset_samples == 2112, f"Expected lag 2112, got {m_exact.delay_offset_samples}"
    assert m_exact.bark_lsd_long_db < 1e-4, f"Expected ~0 LSD on exact copy, got {m_exact.bark_lsd_long_db}"
    assert m_exact.seg_snr_db >= 79.0, f"Expected clipped >=79 dB SegSNR, got {m_exact.seg_snr_db}"
    assert m_deg.delay_offset_samples == 0, f"Expected lag 0 on noisy copy, got {m_deg.delay_offset_samples}"
    assert m_deg.bark_lsd_long_db > m_exact.bark_lsd_long_db
    assert m_deg.seg_snr_db < m_exact.seg_snr_db

    print("pomaac perceptual evaluation harness — self-test PASSED")
    print(f"  zimtohrli installed: {HAS_ZIMTOHRLI}")
    print(f"  exact+2112-delay: offset={m_exact.delay_offset_samples} spl, SegSNR={m_exact.seg_snr_db:.2f} dB, "
          f"Bark-LSD(2048/256)={m_exact.bark_lsd_long_db:.4f}/{m_exact.bark_lsd_short_db:.4f} dB, "
          f"Zimtohrli-MOS={m_exact.zimtohrli_mos}")
    print(f"  noisy-candidate:  offset={m_deg.delay_offset_samples} spl, SegSNR={m_deg.seg_snr_db:.2f} dB, "
          f"Bark-LSD(2048/256)={m_deg.bark_lsd_long_db:.4f}/{m_deg.bark_lsd_short_db:.4f} dB, "
          f"Zimtohrli-MOS={m_deg.zimtohrli_mos}")
    return 0


def default_corpus_dir() -> Path | None:
    env_dir = os.environ.get("POMAAC_CORPUS_DIR")
    return Path(env_dir) if env_dir else None


def print_table(results: list[dict[str, Any]]) -> None:
    if not HAS_ZIMTOHRLI:
        print(
            "[note] `zimtohrli` package is not installed in this environment; "
            "Zimtohrli MOS/distance reported as N/A (install with `uv sync --project scripts/eval --extra zimtohrli`)."
        )
    header = (
        f"{'Track':<28} {'Role':<6} {'Lag':>5} {'SegSNR':>8} "
        f"{'LSD-L':>7} {'LSD-S':>7} {'Z-MOS':>7} {'kbps':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        z_mos = f"{row['zimtohrli_mos']:.3f}" if row["zimtohrli_mos"] is not None else "N/A"
        kbps = f"{row['bitrate_kbps']:.1f}" if row["bitrate_kbps"] is not None else "N/A"
        print(
            f"{row['name'][:28]:<28} {row['role']:<6} {row['delay_offset_samples']:>5d} "
            f"{row['seg_snr_db']:>8.2f} {row['bark_lsd_long_db']:>7.3f} "
            f"{row['bark_lsd_short_db']:>7.3f} {z_mos:>7} {kbps:>7}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Perceptual evaluation harness for pomaac")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic signal verification")
    parser.add_argument("--orig", type=Path, help="Single original uncompressed audio file")
    parser.add_argument("--ref", type=Path, help="Reference encoded/decoded file")
    parser.add_argument("--cand", type=Path, help="Candidate encoded/decoded file (e.g., pomaac)")
    parser.add_argument("--corpus-dir", type=Path, default=default_corpus_dir(), help="Directory of original corpus clips")
    parser.add_argument("--ref-dir", type=Path, help="Directory of reference outputs matching corpus basenames")
    parser.add_argument("--cand-dir", type=Path, help="Directory of candidate outputs matching corpus basenames")
    parser.add_argument("--ffmpeg", type=str, default=None, help="Explicit path to ffmpeg binary for M4A/AAC decoding")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to this path")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    ffmpeg_bin = find_ffmpeg(args.ffmpeg)
    rows: list[dict[str, Any]] = []

    if args.orig is not None:
        orig_audio, orig_sr = load_audio(args.orig, ffmpeg_bin)
        for role, path in (("ref", args.ref), ("cand", args.cand)):
            if path is None:
                continue
            audio, sr = load_audio(path, ffmpeg_bin)
            m = evaluate_pair(args.orig.stem, orig_audio, orig_sr, audio, sr, encoded_path=path)
            entry = asdict(m)
            entry["role"] = role
            rows.append(entry)
    elif args.corpus_dir is not None and (args.ref_dir is not None or args.cand_dir is not None):
        clips = sorted(p for p in args.corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        if not clips:
            print(f"No audio clips found in {args.corpus_dir}", file=sys.stderr)
            return 1
        for clip in clips:
            orig_audio, orig_sr = load_audio(clip, ffmpeg_bin)
            for role, out_dir in (("ref", args.ref_dir), ("cand", args.cand_dir)):
                if out_dir is None:
                    continue
                matches = [p for p in out_dir.iterdir() if p.is_file() and p.stem == clip.stem]
                if not matches:
                    print(f"[warn] Missing {role} output for {clip.name} in {out_dir}", file=sys.stderr)
                    continue
                target = matches[0]
                audio, sr = load_audio(target, ffmpeg_bin)
                m = evaluate_pair(clip.stem, orig_audio, orig_sr, audio, sr, encoded_path=target)
                entry = asdict(m)
                entry["role"] = role
                rows.append(entry)
    else:
        parser.print_help()
        return 2

    print_table(rows)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"zimtohrli_available": HAS_ZIMTOHRLI, "results": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
