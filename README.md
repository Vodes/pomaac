# pomaac

An experimental AAC-LC encoder written primarily in Zig, with a psychoacoustic model and rate control inspired by Apple's AAC encoder.

## Features

- WAV, RF64, Wave64 and FLAC input from files or stdin
- Gapless M4A output with support for FLAC tags and cover art, as well as ADTS and raw AAC output
- Multichannel encoding with up to 8 channels and automatic threading
- A standalone CLI, a Zig library with a C API and Windows compatibility DLLs for qaac (because funny)

## Basic usage

```powershell
pomaac input.flac
```

By default, pomaac writes `input.m4a` next to the source file using TVBR at quality **7.0**. If you're familiar with qaac, this corresponds to `-V 91`.

`--vbr` accepts decimal values from `0.0` to `10.0`. For a target bitrate in kbps, use `--cbr`, `--abr` or `--cvbr`.

```powershell
# Inspect stream info and tags
pomaac --inspect input.flac

# Set the quality and output filename
pomaac input.wav -o output.m4a --vbr 7.5

# Encode multiple files to ADTS AAC in the same output folder
pomaac first.flac second.flac -d out --cbr 192 --format adts
```

pomaac keeps the source sample rate where supported and resamples to 48 kHz otherwise. You can override this with `--rate`, e.g. `--rate 44100`.

### Piping audio

To read from stdin, use `-` as the input and specify an output file with `-o`.

```sh
# In a shell that supports binary pipes
cat input.flac | pomaac - -o output.m4a
```

Piped input requires a WAV or FLAC header. The CLI doesn't support headerless PCM input or writing to stdout. `--format raw` refers to raw AAC output.

### Additional options

- `--fast` trades some quality for speed.
- `--cutoff <hz>` overrides the automatic lowpass cutoff frequency in Hz (`0` = auto, `>= 1000`, clamped to Nyquist).
- `--threads` defaults to automatic selection (`0`). Even for stereo, decoding and resampling can run in parallel with encoding. Use `--threads 1` to disable both pipeline and multichannel threading.
- `--no-delay` reduces priming from 2112 samples to one frame (1024 samples). The decoder still needs that frame for overlap at the start of the stream.
- `--no-gapless` disables delay and padding metadata. For gapless M4A playback, the defaults are sufficient.

See `pomaac --help` for the full list.

## Building

Building requires [Zig 0.17.1](https://ziglang.org/). Run the following from the repository root.

```powershell
zig build -Doptimize=ReleaseFast
zig-out/bin/pomaac --version
```

The examples above assume you have `pomaac` on your PATH. You can also use `zig-out/bin/pomaac` directly.

- `zig build cli` builds the command-line encoder. It links dynamically on Linux with glibc and on Apple platforms, and statically elsewhere.
- `zig build lib` builds the static and shared C libraries and installs [pomaac.h](include/pomaac.h). You can also use `libpomaac` directly from Zig.
- `zig build compat` builds the Windows `CoreFoundation.dll` and `CoreAudioToolbox.dll` shims for qaac. These are included in the default Windows build.

Add `-Dstrip=true` to strip debug symbols. If you're building for other machines, see [CPU dispatch](docs/ARCHITECTURE.md#cpu-dispatch).

## Design and inspirations

pomaac is a clean-room (as much as AI stuff could be) implementation.<br>
The focus is on perceptual quality and rate control, drawing on techniques from several encoders.

- **Apple AAC** for Bark-domain masking, TVBR quality scaling, bit reservoir management and the 2112-sample priming convention.
- **Opus (CELT)** for transient and pure-tone detection, sparsity checks for perceptual noise substitution (PNS) and the intensity stereo downmix.
- **Exhale** for PNS energy estimation, short-window damping and low-frequency protection in mid/side stereo.
- **FFmpeg's NMR AAC coder** for noise-to-mask ratio trellis quantization. The quantizer is written in Zig and the encoder doesn't depend on FFmpeg.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layer boundaries, module map, data flow, threading and CPU dispatch.
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — Zig `0.17.1` conventions, memory ownership, SIMD discipline, and C ABI rules.
- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) — Pinned dependency inventory, rationale (including L-SMASH selection), and license boundaries.
- [docs/TESTING.md](docs/TESTING.md) — Unit/C ABI/cross-compile tests, DSP benchmarks, and perceptual quality evaluation (`Zimtohrli` + Bark LSD + SegSNR).
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Complete third-party provenance and license notices.
