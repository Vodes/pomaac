#!/usr/bin/env python3
"""Multi-encoder perceptual quality & throughput benchmark harness for pomaac.

Encodes a corpus (and optional synthetic stress probes) across CBR, ABR, CVBR,
and TVBR operating points using pomaac and reference encoders (e.g., Apple qaac,
FFmpeg NMR AAC), checks decoder compliance, measures Zimtohrli MOS/distance,
multi-resolution Bark-LSD, SegSNR, gapless alignment, bitrate accuracy, and
encode throughput (x realtime), and optionally diffs against a baseline JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

# Reuse core perceptual metrics from evaluate.py in the same directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import (  # noqa: E402
    AUDIO_EXTS,
    HAS_ZIMTOHRLI,
    evaluate_pair,
    find_ffmpeg,
    load_audio,
)


def tvbr_10_to_apple_127(q: float) -> int:
    q = max(0.0, min(10.0, q))
    if q <= 7.0:
        return int(round(q * 13.0))
    return int(round(91.0 + (q - 7.0) * 12.0))


def tvbr_10_to_ffmpeg_nmr_q(q: float) -> float:
    """Approximate FFmpeg NMR `-q:a` mapping to comparable stereo bitrates."""
    q = max(0.0, min(10.0, q))
    # Anchor roughly: 5.0 -> ~135k (q=1.1), 7.0 -> ~195k (q=3.2), 10.0 -> ~275k (q=10.0)
    if q <= 5.0:
        return round(0.35 + (q / 5.0) * 0.75, 2)
    if q <= 7.0:
        t = (q - 5.0) / 2.0
        return round(1.1 + t * 2.1, 2)
    t = (q - 7.0) / 3.0
    return round(3.2 + t * 6.8, 2)


def probe_ffmpeg_nmr(ffmpeg_bin: str | None) -> bool:
    if not ffmpeg_bin:
        return False
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-h", "encoder=aac"],
            capture_output=True,
            text=True,
            check=False,
        )
        out = proc.stdout + "\n" + proc.stderr
        return "nmr" in out and "aac_rc" in out
    except OSError:
        return False


def parse_mode(spec: str) -> tuple[str, float]:
    parts = spec.strip().lower().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid mode '{spec}'; expected kind:value (e.g. cbr:128, tvbr:7.0)")
    kind, val_s = parts
    if kind not in {"cbr", "abr", "cvbr", "tvbr"}:
        raise ValueError(f"Unsupported mode kind '{kind}'")
    return kind, float(val_s)


def format_mode_tag(kind: str, val: float) -> str:
    if kind == "tvbr":
        return f"tvbr_{val:.1f}"
    return f"{kind}_{int(round(val))}"


def run_timed(cmd: list[str]) -> tuple[float, subprocess.CompletedProcess[str]]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    return elapsed, proc


def verify_decode_clean(ffmpeg_bin: str, encoded_path: Path) -> list[str]:
    """Decode stream with ffmpeg -v warning and return any warning/error lines."""
    proc = subprocess.run(
        [ffmpeg_bin, "-v", "warning", "-i", str(encoded_path), "-map_metadata", "-1", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    msgs = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
    if proc.returncode != 0:
        msgs.append(f"ffmpeg exit code {proc.returncode}")
    return msgs


def build_encode_cmd(
    encoder: str,
    bin_path: str,
    kind: str,
    val: float,
    in_path: Path,
    out_path: Path,
) -> list[str] | None:
    if encoder in {"pomaac", "pomaac_fast"}:
        cmd = [bin_path, str(in_path), "-o", str(out_path), "-q", "--no-progress"]
        if kind == "tvbr":
            cmd += ["--vbr", f"{val:.2f}"]
        elif kind == "cbr":
            cmd += ["--cbr", str(int(round(val)))]
        elif kind == "abr":
            cmd += ["--abr", str(int(round(val)))]
        elif kind == "cvbr":
            cmd += ["--cvbr", str(int(round(val)))]
        if encoder == "pomaac_fast":
            cmd.append("--fast")
        return cmd

    if encoder == "qaac":
        cmd = [bin_path, "--silent", "--no-optimize", "-o", str(out_path)]
        if kind == "tvbr":
            cmd += ["--tvbr", str(tvbr_10_to_apple_127(val))]
        elif kind == "cbr":
            cmd += ["--cbr", str(int(round(val)))]
        elif kind == "abr":
            cmd += ["--abr", str(int(round(val)))]
        elif kind == "cvbr":
            cmd += ["--cvbr", str(int(round(val)))]
        cmd.append(str(in_path))
        return cmd

    if encoder == "ffmpeg_nmr":
        cmd = [bin_path, "-v", "error", "-y", "-i", str(in_path), "-c:a", "aac", "-aac_coder", "nmr"]
        if kind == "cbr":
            cmd += ["-aac_rc", "cbr", "-b:a", f"{int(round(val))}k"]
        elif kind == "abr":
            cmd += ["-aac_rc", "abr", "-b:a", f"{int(round(val))}k"]
        elif kind == "cvbr":
            cmd += ["-aac_rc", "abr", "-b:a", f"{int(round(val))}k"]
        elif kind == "tvbr":
            cmd += ["-q:a", f"{tvbr_10_to_ffmpeg_nmr_q(val):.2f}"]
        cmd.append(str(out_path))
        return cmd

    return None


def generate_synthetic_probes(dst_dir: Path, sr: int = 48_000, duration_s: float = 3.0) -> list[Path]:
    """Generate deterministic 48 kHz stereo edge-case probes for codec stress testing."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1337)
    paths: list[Path] = []

    def save(name: str, left: np.ndarray, right: np.ndarray) -> None:
        audio = np.stack([left, right], axis=1)
        peak = float(np.max(np.abs(audio)))
        if peak > 0.92:
            audio = audio * (0.92 / peak)
        p = dst_dir / name
        sf.write(str(p), audio, sr, subtype="PCM_16")
        paths.append(p)

    # 1. Pure tones (100 Hz bass + 1 kHz + 4 kHz) — tests leak_boost, LF tone veto, pure-tone SNR
    l1 = 0.45 * np.sin(2 * np.pi * 100.0 * t) + 0.25 * np.sin(2 * np.pi * 1000.0 * t) + 0.12 * np.sin(2 * np.pi * 4000.0 * t)
    r1 = 0.45 * np.sin(2 * np.pi * 100.0 * t + 0.2) + 0.25 * np.sin(2 * np.pi * 1000.0 * t) + 0.12 * np.sin(2 * np.pi * 4015.0 * t)
    save("syn_01_pure_tones.wav", l1, r1)

    # 2. Castanet-like sharp impulses over quiet bed — tests pre-echo, short-window grouping, TNS
    l2 = 0.015 * np.sin(2 * np.pi * 220.0 * t)
    r2 = 0.015 * np.sin(2 * np.pi * 220.0 * t)
    for idx in range(int(0.25 * sr), n - 1024, int(0.32 * sr)):
        k = np.arange(512, dtype=np.float64)
        env = np.exp(-k / 28.0)
        click = 0.75 * env * (
            np.sin(2 * np.pi * 3200.0 * k / sr)
            + 0.7 * np.sin(2 * np.pi * 6800.0 * k / sr)
            + 0.4 * rng.normal(0.0, 0.35, size=512)
        )
        l2[idx : idx + 512] += click
        r2[idx : idx + 512] += 0.92 * click
    save("syn_02_castanet_impulses.wav", l2, r2)

    # 3. Harpsichord-like plucked harmonic onsets — tests spectral transient catch-up + tonal masking
    l3 = np.zeros(n, dtype=np.float64)
    r3 = np.zeros(n, dtype=np.float64)
    freqs = [261.63, 329.63, 392.00, 523.25, 440.00, 349.23]
    for i, f0 in enumerate(freqs):
        start = int((0.15 + i * 0.45) * sr)
        length = min(n - start, int(0.60 * sr))
        if length <= 0:
            continue
        kt = np.arange(length, dtype=np.float64) / sr
        note = np.zeros(length, dtype=np.float64)
        for h in range(1, 14):
            if f0 * h < 16_000.0:
                note += (0.5 / (h ** 0.75)) * np.exp(-kt * (2.5 + 0.6 * h)) * np.sin(2 * np.pi * f0 * h * kt)
        l3[start : start + length] += 0.4 * note
        r3[start : start + length] += 0.35 * note
    save("syn_03_harpsichord_onset.wav", l3, r3)

    # 4. Applause / flat broadband noise bursts — tests PNS, anti-birdies, dense-noise stability
    raw_l = rng.normal(0.0, 1.0, size=n)
    raw_r = rng.normal(0.0, 1.0, size=n)
    sos = signal.butter(2, [300.0, 15000.0], btype="bandpass", fs=sr, output="sos")
    l4 = 0.20 * signal.sosfilt(sos, raw_l)
    r4 = 0.20 * signal.sosfilt(sos, raw_r)
    for idx in range(0, n - 400, int(0.07 * sr)):
        k = np.arange(400, dtype=np.float64)
        clap = 0.45 * np.exp(-k / 45.0) * rng.normal(0.0, 1.0, size=400)
        if (idx // int(0.07 * sr)) % 2 == 0:
            l4[idx : idx + 400] += clap
            r4[idx : idx + 400] += 0.35 * clap
        else:
            l4[idx : idx + 400] += 0.35 * clap
            r4[idx : idx + 400] += clap
    save("syn_04_applause_noise.wav", l4, r4)

    # 5. Hard-panned stereo (L-only harmonic melody, R-only HF percussion, centered bass)
    bass = 0.30 * np.sin(2 * np.pi * 82.41 * t) + 0.15 * np.sin(2 * np.pi * 164.81 * t)
    l5 = bass.copy()
    r5 = bass.copy()
    l5 += 0.35 * (np.sin(2 * np.pi * 587.33 * t) + 0.5 * np.sin(2 * np.pi * 1174.66 * t) + 0.25 * np.sin(2 * np.pi * 2349.32 * t))
    hp = signal.butter(4, 5000.0, btype="highpass", fs=sr, output="sos")
    hat_noise = signal.sosfilt(hp, rng.normal(0.0, 1.0, size=n))
    env_r = 0.15 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)) ** 4
    r5 += env_r * hat_noise
    save("syn_05_hard_panned_stereo.wav", l5, r5)

    # 6. Bandlimited 12 kHz music-like signal — tests adaptive signal bandwidth detection
    lp = signal.butter(8, 12_000.0, btype="lowpass", fs=sr, output="sos")
    base_l = 0.25 * np.sin(2 * np.pi * 330.0 * t) + 0.18 * np.sin(2 * np.pi * 990.0 * t) + 0.22 * rng.normal(0.0, 1.0, size=n)
    base_r = 0.25 * np.sin(2 * np.pi * 330.0 * t) + 0.18 * np.sin(2 * np.pi * 1320.0 * t) + 0.22 * rng.normal(0.0, 1.0, size=n)
    l6 = signal.sosfilt(lp, base_l)
    r6 = signal.sosfilt(lp, base_r)
    save("syn_06_bandlimited_12k.wav", l6, r6)

    return paths


def summarize_mode_encoder(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    z_mos = [r["zimtohrli_mos"] for r in rows if r["zimtohrli_mos"] is not None]
    z_dist = [r["zimtohrli_distance"] for r in rows if r["zimtohrli_distance"] is not None]
    lsd_l = [r["bark_lsd_long_db"] for r in rows]
    lsd_s = [r["bark_lsd_short_db"] for r in rows]
    seg = [r["seg_snr_db"] for r in rows]
    kbps = [r["bitrate_kbps"] for r in rows if r["bitrate_kbps"] is not None]
    total_dur = sum(r["duration_s"] for r in rows)
    total_enc = sum(r["encode_time_s"] for r in rows)
    decode_errs = sum(len(r["decode_warnings"]) for r in rows)
    max_lag = max(abs(r["delay_offset_samples"]) for r in rows)
    return {
        "clips": len(rows),
        "mean_z_mos": round(float(np.mean(z_mos)), 4) if z_mos else None,
        "min_z_mos": round(float(np.min(z_mos)), 4) if z_mos else None,
        "mean_z_dist": round(float(np.mean(z_dist)), 6) if z_dist else None,
        "max_z_dist": round(float(np.max(z_dist)), 6) if z_dist else None,
        "mean_lsd_long": round(float(np.mean(lsd_l)), 4),
        "mean_lsd_short": round(float(np.mean(lsd_s)), 4),
        "mean_seg_snr": round(float(np.mean(seg)), 3),
        "mean_kbps": round(float(np.mean(kbps)), 2) if kbps else None,
        "total_duration_s": round(total_dur, 3),
        "total_encode_s": round(total_enc, 3),
        "speed_x_rt": round(total_dur / total_enc, 1) if total_enc > 0 else 0.0,
        "max_abs_lag": int(max_lag),
        "decode_warnings": int(decode_errs),
    }


def print_summary_table(
    summary: dict[str, dict[str, dict[str, Any]]],
    baseline_summary: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    if not HAS_ZIMTOHRLI:
        print("[warning] zimtohrli is not installed; Z-MOS / Z-Dist unavailable.")

    header = (
        f"{'Mode':<10} {'Encoder':<12} {'Z-MOS':>7} {'MinMOS':>7} {'Z-Dist':>8} "
        f"{'LSD-L':>6} {'LSD-S':>6} {'SegSNR':>7} {'kbps':>6} {'xRT':>6} {'Lag':>4} {'Warn':>4}"
    )
    if baseline_summary is not None:
        header += f" | {'dMOS':>7} {'dLSD-L':>7} {'dLSD-S':>7} {'TimeX':>6}"
    print(header)
    print("-" * len(header))

    for mode_tag, enc_map in summary.items():
        for enc_name, s in enc_map.items():
            if not s:
                continue
            zm = f"{s['mean_z_mos']:.3f}" if s.get("mean_z_mos") is not None else "N/A"
            mm = f"{s['min_z_mos']:.3f}" if s.get("min_z_mos") is not None else "N/A"
            zd = f"{s['mean_z_dist']:.5f}" if s.get("mean_z_dist") is not None else "N/A"
            kb = f"{s['mean_kbps']:.1f}" if s.get("mean_kbps") is not None else "N/A"
            line = (
                f"{mode_tag:<10} {enc_name:<12} {zm:>7} {mm:>7} {zd:>8} "
                f"{s['mean_lsd_long']:>6.3f} {s['mean_lsd_short']:>6.3f} "
                f"{s['mean_seg_snr']:>7.2f} {kb:>6} {s['speed_x_rt']:>6.1f} "
                f"{s['max_abs_lag']:>4d} {s['decode_warnings']:>4d}"
            )
            if baseline_summary is not None:
                b = baseline_summary.get(mode_tag, {}).get(enc_name)
                if b and b.get("mean_z_mos") is not None and s.get("mean_z_mos") is not None:
                    dmos = s["mean_z_mos"] - b["mean_z_mos"]
                    dlsdl = s["mean_lsd_long"] - b["mean_lsd_long"]
                    dlsds = s["mean_lsd_short"] - b["mean_lsd_short"]
                    tx = s["total_encode_s"] / b["total_encode_s"] if b["total_encode_s"] > 0 else 1.0
                    line += f" | {dmos:>+7.4f} {dlsdl:>+7.4f} {dlsds:>+7.4f} {tx:>5.2f}x"
                else:
                    line += " |       -       -       -      -"
            print(line)
        print("-" * len(header))


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-encoder perceptual & speed benchmark for pomaac")
    parser.add_argument("--pomaac-bin", type=Path, required=True, help="Path to pomaac executable")
    parser.add_argument("--qaac-bin", type=Path, default=None, help="Optional path to qaac64 executable")
    parser.add_argument("--ffmpeg", type=str, default=None, help="Explicit path to ffmpeg binary")
    parser.add_argument("--no-ffmpeg-nmr", action="store_true", help="Skip FFmpeg NMR reference encoding")
    parser.add_argument("--include-fast", action="store_true", help="Also benchmark pomaac --fast")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Directory of WAV/FLAC corpus clips")
    parser.add_argument("--synthetic", action="store_true", help="Also run synthetic edge-case probes")
    parser.add_argument(
        "--modes",
        type=str,
        default="cbr:64,cbr:96,cbr:128,abr:128,tvbr:5.0,tvbr:7.0,tvbr:10.0",
        help="Comma-separated list of modes (e.g. cbr:64,cbr:128,tvbr:7.0)",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Scratch output directory for encoded files")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON benchmark report")
    parser.add_argument("--compare", type=Path, default=None, help="Baseline JSON report to diff against")
    parser.add_argument("--per-clip", action="store_true", help="Print per-clip breakdown for pomaac vs qaac")
    args = parser.parse_args()

    ffmpeg_bin = find_ffmpeg(args.ffmpeg)
    if not ffmpeg_bin:
        print("Error: ffmpeg is required for decoding M4A/AAC outputs.", file=sys.stderr)
        return 2

    if not args.pomaac_bin.exists():
        print(f"Error: pomaac binary not found: {args.pomaac_bin}", file=sys.stderr)
        return 2

    modes = [parse_mode(m) for m in args.modes.split(",") if m.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    encoders: list[tuple[str, str]] = [("pomaac", str(args.pomaac_bin))]
    if args.include_fast:
        encoders.append(("pomaac_fast", str(args.pomaac_bin)))
    if args.qaac_bin and args.qaac_bin.exists():
        encoders.append(("qaac", str(args.qaac_bin)))
    if not args.no_ffmpeg_nmr and probe_ffmpeg_nmr(ffmpeg_bin):
        encoders.append(("ffmpeg_nmr", ffmpeg_bin))
    elif not args.no_ffmpeg_nmr:
        print("[note] ffmpeg on PATH does not support `-aac_coder nmr`; skipping ffmpeg_nmr.")

    clips: list[Path] = []
    if args.corpus_dir:
        clips.extend(
            sorted(
                p for p in args.corpus_dir.iterdir()
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS
            )
        )
    if args.synthetic:
        clips.extend(generate_synthetic_probes(args.out_dir / "synthetic_src"))

    if not clips:
        print("Error: no audio clips found (pass --corpus-dir and/or --synthetic).", file=sys.stderr)
        return 2

    # Assign collision-free clip IDs (preserving stem when unique, adding suffix on stem collision).
    stem_counts: dict[str, int] = {}
    for clip in clips:
        stem_counts[clip.stem] = stem_counts.get(clip.stem, 0) + 1
    clip_ids: dict[Path, str] = {
        clip: (clip.stem if stem_counts[clip.stem] == 1 else f"{clip.stem}_{clip.suffix.lstrip('.').lower()}")
        for clip in clips
    }

    # Pre-load originals once so decoding originals is not repeated across modes/encoders.
    orig_cache: dict[str, tuple[np.ndarray, int]] = {}
    for clip in clips:
        orig_cache[clip_ids[clip]] = load_audio(clip, ffmpeg_bin)

    all_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    summary: dict[str, dict[str, dict[str, Any]]] = {}

    for kind, val in modes:
        mode_tag = format_mode_tag(kind, val)
        all_rows[mode_tag] = {}
        summary[mode_tag] = {}

        for enc_name, bin_path in encoders:
            enc_dir = args.out_dir / mode_tag / enc_name
            enc_dir.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, Any]] = []

            for clip in clips:
                cid = clip_ids[clip]
                out_m4a = enc_dir / f"{cid}.m4a"
                cmd = build_encode_cmd(enc_name, bin_path, kind, val, clip, out_m4a)
                if cmd is None:
                    continue
                elapsed, proc = run_timed(cmd)
                if proc.returncode != 0 or not out_m4a.exists():
                    print(
                        f"[error] {enc_name} failed on {clip.name} ({mode_tag}): "
                        f"rc={proc.returncode} {proc.stderr.strip()}",
                        file=sys.stderr,
                    )
                    continue

                warnings = verify_decode_clean(ffmpeg_bin, out_m4a) if enc_name.startswith("pomaac") else []
                orig_audio, orig_sr = orig_cache[cid]
                dec_audio, dec_sr = load_audio(out_m4a, ffmpeg_bin)
                metrics = evaluate_pair(cid, orig_audio, orig_sr, dec_audio, dec_sr, out_m4a)
                row = asdict(metrics)
                row["encode_time_s"] = round(elapsed, 4)
                row["decode_warnings"] = warnings
                row["is_synthetic"] = cid.startswith("syn_")
                rows.append(row)

            all_rows[mode_tag][enc_name] = rows
            corpus_rows = [r for r in rows if not r["is_synthetic"]]
            summary[mode_tag][enc_name] = summarize_mode_encoder(corpus_rows if corpus_rows else rows)

    baseline_summary: dict[str, dict[str, dict[str, Any]]] | None = None
    baseline_syn_summary: dict[str, dict[str, dict[str, Any]]] | None = None
    baseline_tracks: dict[str, dict[str, list[dict[str, Any]]]] | None = None
    if args.compare and args.compare.exists():
        baseline_data = json.loads(args.compare.read_text(encoding="utf-8"))
        baseline_summary = baseline_data.get("summary")
        baseline_syn_summary = baseline_data.get("synthetic_summary")
        baseline_tracks = baseline_data.get("tracks")

    print("\n=== CORPUS BENCHMARK SUMMARY ===")
    print_summary_table(summary, baseline_summary)

    # If synthetic probes were also included alongside corpus clips, print their summary separately.
    has_syn = any(
        any(r["is_synthetic"] for r in rows)
        for enc_map in all_rows.values()
        for rows in enc_map.values()
    )
    has_real = any(
        any(not r["is_synthetic"] for r in rows)
        for enc_map in all_rows.values()
        for rows in enc_map.values()
    )
    syn_summary: dict[str, dict[str, dict[str, Any]]] = {}
    if has_syn and has_real:
        for mode_tag, enc_map in all_rows.items():
            syn_summary[mode_tag] = {}
            for enc_name, rows in enc_map.items():
                syn_rows = [r for r in rows if r["is_synthetic"]]
                syn_summary[mode_tag][enc_name] = summarize_mode_encoder(syn_rows)
        print("\n=== SYNTHETIC STRESS PROBES SUMMARY ===")
        print_summary_table(syn_summary, baseline_syn_summary)

    if args.per_clip:
        print("\n=== PER-CLIP Z-MOS BREAKDOWN (pomaac vs baseline/qaac/ffmpeg_nmr) ===")
        for mode_tag, enc_map in all_rows.items():
            b_enc = baseline_tracks.get(mode_tag, {}) if baseline_tracks else {}
            p_rows = {r["name"]: r for r in enc_map.get("pomaac", [])}
            bp_rows = {r["name"]: r for r in b_enc.get("pomaac", [])}
            q_rows = {r["name"]: r for r in (enc_map.get("qaac") or b_enc.get("qaac", []))}
            f_rows = {r["name"]: r for r in (enc_map.get("ffmpeg_nmr") or b_enc.get("ffmpeg_nmr", []))}
            print(f"\n[{mode_tag}]")
            print(f"{'Track':<34} {'pomaac':>7} {'base':>7} {'dBase':>7} {'qaac':>7} {'ff_nmr':>7} {'p-q':>7} {'p_kbps':>7} {'q_kbps':>7}")
            for name, pr in p_rows.items():
                pm = pr["zimtohrli_mos"]
                bm = bp_rows[name]["zimtohrli_mos"] if name in bp_rows else None
                qm = q_rows[name]["zimtohrli_mos"] if name in q_rows else None
                fm = f_rows[name]["zimtohrli_mos"] if name in f_rows else None
                dbase = (pm - bm) if (pm is not None and bm is not None) else None
                diff = (pm - qm) if (pm is not None and qm is not None) else None
                pms = f"{pm:.3f}" if pm is not None else "N/A"
                bms = f"{bm:.3f}" if bm is not None else "N/A"
                dbs = f"{dbase:+.3f}" if dbase is not None else "N/A"
                qms = f"{qm:.3f}" if qm is not None else "N/A"
                fms = f"{fm:.3f}" if fm is not None else "N/A"
                ds = f"{diff:+.3f}" if diff is not None else "N/A"
                pk = f"{pr['bitrate_kbps']:.1f}" if pr["bitrate_kbps"] is not None else "N/A"
                qk = f"{q_rows[name]['bitrate_kbps']:.1f}" if name in q_rows and q_rows[name]["bitrate_kbps"] is not None else "N/A"
                print(f"{name[:34]:<34} {pms:>7} {bms:>7} {dbs:>7} {qms:>7} {fms:>7} {ds:>7} {pk:>7} {qk:>7}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "modes": [format_mode_tag(k, v) for k, v in modes],
            "encoders": [e[0] for e in encoders],
            "summary": summary,
            "synthetic_summary": syn_summary,
            "tracks": all_rows,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
