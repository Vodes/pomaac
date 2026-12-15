# Architecture

`pomaac` is split into three strictly layered components so the AAC encoder core (`libpomaac`) remains lightweight, embeddable, and completely independent of CLI, file I/O, container muxing, and OS-specific compatibility shims.

## Layer Boundaries

```
+-------------------------------------------------------------------+
|  src/cli/        pomaac CLI executable (statically linked)        |
|  src/io/         dr_wav (WAV/RF64/W64), libFLAC (FLAC), raw PCM   |
|  src/resample/   r8brain-free-src (thin C ABI wrapper)            |
|  src/mux/        L-SMASH (M4A/MP4 + gapless + tags), ADTS, raw    |
|  src/meta/       Unified TagSet (Vorbis comments, WAV, MP4 itunes)|
+----------------------------------+--------------------------------+
                                   |
                                   v  Zig module `libpomaac`
+-------------------------------------------------------------------+
|  src/core/       libpomaac — AAC encoder core                     |
|  include/        pomaac.h (stable C99 ABI, `pomaac_*` symbols)    |
|  ONLY deps:      Zig stdlib + PFFFT (single-precision 64/512 FFT) |
+----------------------------------+--------------------------------+
                                   ^
                                   |  Zig module `libpomaac`
+-------------------------------------------------------------------+
|  src/compat/     Slim Windows qaac compatibility DLLs             |
|                  CoreFoundation.dll + CoreAudioToolbox.dll        |
|  res/            CoreAudioToolbox.rc (US-English 0409, 7.10.9.0)  |
+-------------------------------------------------------------------+
```

### 1. Core Library (`src/core/` — `libpomaac`)

- **Public entry**: `src/core/root.zig` (Zig module `libpomaac`) and `src/core/c_api.zig` + `include/pomaac.h` (C99 ABI static & shared libraries).
- **Zero external media/OS dependencies**: Depends solely on Zig `std` and `PFFFT`.
- **Streaming PCM push/pull model** (`src/core/encoder.zig`):
  - `Encoder.init(allocator, config)` validates configuration, generates `AudioSpecificConfig`, initializes PFFFT 64/512 plans, and pre-allocates `Workspace` (PCM ring buffer, working MDCT/MDST/psy/quant/packet buffers).
  - `pushInterleavedF32(samples)` / `pushPlanarF32(planes, frames)` queues PCM without allocating.
  - `pullPacket(out_buf)` emits one encoded ISO/IEC 14496-3 AAC-LC access unit (raw or ADTS-wrapped) per 1024-sample frame with zero heap allocations.
  - `flush()` / `finishStats()` enters EOF drain mode, computes exact trailing padding (`(1024 - (total_in + priming) % 1024) % 1024`), and drains all remaining frames including exact `2112`-sample AAC-LC priming delay.
- **DSP module tree (native Zig)**:
  - `simd/{dispatch,ops}.zig` — Runtime CPU feature detection (`cpuid` + `xgetbv` on x86-64, NEON on AArch64), portable `@Vector(8, f32)` / `@Vector(4, f32)` DSP kernels, and vectorized Viterbi trellis transitions.
  - `fft/{pffft,reference}.zig` — Safe RAII wrapper around `PFFFT` (64-pt & 512-pt complex plans with 32-byte aligned scratch) + pure-Zig reference DFT for verification.
  - `tables/{root,sfb,window,huffman,quant}.zig` — `comptime`-generated ISO/IEC 14496-3 scalefactor band boundaries, sine & KBD windows, complete Huffman codebooks (HCB 1..11 + scalefactor HCB with sign-fused cost tables), and `x^(3/4)` / `2^(sf/4)` quantizer LUTs with per-level MSE rounding borders.
  - `bitstream/{writer,asc,adts,frame}.zig` — Big-endian MSB-first `BitWriter`, `AudioSpecificConfig`, 7-byte ADTS header, and full ISO/IEC 14496-3 `raw_data_block` writer (SCE/CPE/LFE, long & grouped short blocks, multi-filter TNS, M/S, PNS codebook 13, IS codebooks 14/15, Huffman sections & scalefactors).
  - `mdct/mdct.zig` — PFFFT-backed 2048-pt long & 8x256-pt short forward MDCT/MDST with ISO 4-state window transitions (`ONLY_LONG`, `LONG_START`, `EIGHT_SHORT`, `LONG_STOP`).
  - `psy/{model,heuristics,block_switch}.zig` — Apple-inspired Bark-domain asymmetric spreading, multi-cue tonality (SFM + inter-frame MCLT correlation + 8-frame stationarity), bidirectional leakage & peak-prominence boosts, spectral ParCor micro-transient guard, stereo/surround cross-talk floors, ATH-referenced adaptive bandwidth, Opus-inspired 512-sample aligned bidirectional temporal-masking + covariance-LPC pure-tone switcher, dynamic KBD/SINE window shape selection, and short-window grouping.
  - `tns/tns.zig` — Multi-filter (`1..3`) long & short Temporal Noise Shaping LPC analysis (spectral whitening, Gaussian lag window, Levinson-Durbin, ISO `asin`/`sin` reflection quantization, stereo CPE TNS synchronization, in-place analysis FIR).
  - `stereo/stereo.zig` — Persistent stereo-state mask-cost-aware Mid/Side stereo (`mask_present` 0/1/2 with Exhale-inspired low-frequency BMLD protection & hard-panned `MS_ALL` veto) and dual-path Opus-inspired MRC Intensity Stereo (codebooks 14/15).
  - `quant/{quantizer,nmr_trellis,fast_quant,pns,sections,rate_control}.zig` — Pooled multi-channel NMR Viterbi scalefactor trellis (loudness-weighted low-rate -> pure perceptual high-rate/TVBR) with gather-free SIMD R-D evaluation and targeted inner RDO, lightweight `--fast` quantizer, conservative dual-trigger RDO PNS (codebook 13, with Opus 3-point CDF sparsity gating and Exhale outlier-trimmed energy + short-group damping), exact branch-and-bound DP Huffman sectioning, and complexity-driven TVBR/CBR/ABR/CVBR bit-reservoir rate controller with warm-start lambda/overhead predictors.

### 2. HE-AAC / SBR Extension Seams

`Profile` includes `.aac_lc`, `.he_aac_v1`, and `.he_aac_v2`. `AudioSpecificConfig` encoding, `StreamInfo` (`frame_samples`, `priming_samples`, `extension_sample_rate`), and `Encoder`'s `ExtensionPipeline` union are structured so QMF analysis, SBR envelope estimation, and `FIL` extension payloads can be added later without breaking the AAC-LC API or C ABI.

### 3. Media, Resampling, Muxing & CLI (`src/{meta,io,resample,mux,cli}/`)

- **Metadata (`src/meta/tags.zig`)**: Format-agnostic `TagSet` (title, artist, album, album artist, genre, comment, date, track/disc numbers, artwork MIME + bytes, gapless priming/padding/total frames).
- **Audio input (`src/io/`)**: Unified `AudioSource` streaming interleaved `f32` frames from WAV/RF64/Wave64 (`dr_wav`), FLAC (`libFLAC`, extracting Vorbis comments + `PICTURE` artwork), and raw PCM.
- **Resampling (`src/resample/`)**: Thin C ABI shim (`r8brain_shim.h` / `r8brain_shim.cpp`) wrapping `r8b::CDSPResampler24` with per-channel instances.
- **Muxing (`src/mux/`)**:
  - `mp4.zig`: `L-SMASH` M4A/MP4 writer configuring `esds` (`AudioSpecificConfig`), gapless `edts`/`elst` edit list, `roll` sample grouping (`sbgp`/`sgpd`), Apple `iTunSMPB` freeform atom, and iTunes `meta`/`ilst` tags + artwork.
  - `adts_raw.zig`: Raw AAC and ADTS file output.
- **CLI (`src/cli/`)**: Modern batch-capable CLI (`pomaac [options] <input>...`, `--inspect`, `--version`, `--help`) powered by `zig-clap` (`args.zig`), streaming telemetry (`pipeline.zig`), and a color-aware `std.Io.Terminal` live progress UI (`ui.zig` with `OSC 9;4` taskbar progress and non-TTY fallback).

### 4. Slim Windows `qaac` Compatibility Layer (`src/compat/`)

- Separate shared-library build step (`zig build compat`, enabled by default on Windows targets):
  - `CoreFoundation.dll` (`src/compat/cf/root.zig`, `CoreFoundation.def`): Minimal ref-counted `CFString`, `CFData`, `CFNumber`, `CFArray`, `CFDictionary`, `CFURL`, `CFPropertyList` surface.
  - `CoreAudioToolbox.dll` (`src/compat/at/{types,root}.zig`, `CoreAudioToolbox.def`, `res/CoreAudioToolbox.rc`): Minimal `AudioConverterNew`/`Dispose`/`GetProperty`/`SetProperty`/`FillComplexBuffer`/`GetPropertyInfo` + `AudioFormatGetProperty`/`GetPropertyInfo` surface with US-English (`0409`) `7.10.9.0` version resource.
- Translates Apple CoreAudio configuration/callback pulls straight into `libpomaac.Encoder` without leaking Apple types into `src/core/`.
