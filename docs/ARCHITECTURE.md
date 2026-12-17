# Architecture

The CLI and the Windows qaac DLLs both pass PCM to `libpomaac` and receive AAC packets in return. Input formats and container handling stay outside the encoder core, which depends only on the Zig standard library and PFFFT.

## Encoding a stream

The Zig entry point is [libpomaac.Encoder](../src/core/root.zig). The [C API](../include/pomaac.h) wraps the same encoder in [c_api.zig](../src/core/c_api.zig).

1. Call `Encoder.init(allocator, config)` and pair it with `defer encoder.deinit()`. This sets up the PCM queue, FFT plans, scratch buffers and any worker threads. For MP4, pass the result of `audioSpecificConfig()` to the muxer.
2. Feed it interleaved or planar floats with `pushInterleavedF32` or `pushPlanarF32`. Check how many frames it accepted. If the queue fills up, pull packets before passing in the rest.
3. Call `pullPacket(out_buf)` until you get `.need_more_input`. Each packet contains 1024 samples per channel, either as a raw AAC-LC access unit or with an ADTS header.
4. Once you've pushed the last samples, call `flush()` and keep pulling until `.end_of_stream`. Then use `finishStats()` to get the input length, priming and trailing padding for gapless playback.

The core uses 2112 samples of priming. The CLI handles `--no-delay` in [pipeline.zig](../src/cli/pipeline.zig) by adding 960 samples of silence and dropping two packets. That leaves `2112 + 960 - 2 × 1024 = 1024` samples for the first overlap.

Only AAC-LC is implemented. The HE-AAC profile values in [config.zig](../src/core/config.zig) are reserved and currently return `error.UnsupportedProfile`.

## Threading

The CLI and encoder handle threading independently.

- **CLI** — A producer thread can decode and resample the next chunk while the main thread encodes. This also works for mono and stereo. If the thread can't start, the CLI falls back to doing both in sequence.
- **Encoder** — [ChannelPool](../src/core/pool.zig) splits work within a frame across channel elements and individual channels. This includes the filterbank, psychoacoustic analysis, TNS and parts of quantization. The caller participates in the work. The pool reuses its helpers across frames and keeps the reduction order deterministic.

With `--threads 0` (auto), the encoder stays single-threaded below four non-LFE channels. Otherwise it uses up to the number of non-LFE channels, available CPUs or eight, whichever is lowest. An explicit value from 2 to 255 caps the encoder at the channel count or eight, whichever is lower. The CLI's decode thread is separate, so `--threads 2` can still mean three threads. Use `--threads 1` to disable both.

## CPU dispatch

On x86-64 targets without both AVX2 and FMA enabled at compile time, [build.zig](../build.zig) bundles a second encoder compiled for `x86_64_v3` by default. At initialization, [dispatch.zig](../src/core/dispatch.zig) selects it if the CPU and OS pass the [CPUID and XGETBV checks](../src/core/simd/dispatch.zig). Otherwise it uses the encoder built for the original target.

For a portable x86-64 build, use `-Dcpu=baseline`. Add `-Druntime-dispatch=false` if you want to test the baseline path even on a newer CPU. In Zig, `libpomaac.Encoder` handles runtime dispatch. Using `libpomaac.encoder.Encoder` directly bypasses it.

## DSP modules in `src/core/`

- `simd/{dispatch,ops}.zig` — Runtime CPU feature detection (`cpuid` + `xgetbv` on x86-64, NEON on AArch64), portable `@Vector(8, f32)` / `@Vector(4, f32)` DSP kernels, and vectorized Viterbi trellis transitions.
- `fft/{pffft,reference}.zig` — Wrapper around `PFFFT` (64-pt & 512-pt complex plans with 32-byte aligned scratch) + pure-Zig reference DFT for verification.
- `tables/{root,sfb,window,huffman,quant}.zig` — `comptime`-generated ISO/IEC 14496-3 scalefactor band boundaries, sine & KBD windows, complete Huffman codebooks (HCB 1..11 + scalefactor HCB with sign-fused cost tables), and `x^(3/4)` / `2^(sf/4)` quantizer LUTs with per-level MSE rounding borders.
- `bitstream/{writer,asc,adts,frame}.zig` — Big-endian MSB-first `BitWriter`, `AudioSpecificConfig`, 7-byte ADTS header, and full ISO/IEC 14496-3 `raw_data_block` writer (SCE/CPE/LFE, long & grouped short blocks, multi-filter TNS, M/S, PNS codebook 13, IS codebooks 14/15, Huffman sections & scalefactors).
- `mdct/mdct.zig` — PFFFT-backed 2048-pt long & 8x256-pt short forward MDCT/MDST with ISO 4-state window transitions (`ONLY_LONG`, `LONG_START`, `EIGHT_SHORT`, `LONG_STOP`).
- `psy/{model,heuristics,block_switch}.zig` — Apple-inspired Bark-domain asymmetric spreading, multi-cue tonality (SFM + inter-frame MCLT correlation + 8-frame stationarity), bidirectional leakage & peak-prominence boosts, spectral ParCor micro-transient guard, stereo/surround cross-talk floors, ATH-referenced adaptive bandwidth, Opus-inspired 512-sample aligned bidirectional temporal-masking + covariance-LPC pure-tone switcher, dynamic KBD/SINE window shape selection, and short-window grouping.
- `tns/tns.zig` — Multi-filter (`1..3`) long & short Temporal Noise Shaping LPC analysis (spectral whitening, Gaussian lag window, Levinson-Durbin, ISO `asin`/`sin` reflection quantization, stereo CPE TNS synchronization, in-place analysis FIR).
- `stereo/stereo.zig` — Persistent stereo-state mask-cost-aware Mid/Side stereo (`mask_present` 0/1/2 with Exhale-inspired low-frequency BMLD protection & hard-panned `MS_ALL` veto) and dual-path Opus-inspired MRC Intensity Stereo (codebooks 14/15).
- `quant/{quantizer,nmr_trellis,fast_quant,pns,sections,rate_control}.zig` — Pooled multi-channel NMR Viterbi scalefactor trellis (loudness-weighted low-rate -> pure perceptual high-rate/TVBR) with gather-free SIMD R-D evaluation and targeted inner RDO, lightweight `--fast` quantizer, conservative dual-trigger RDO PNS (codebook 13, with Opus 3-point CDF sparsity gating and Exhale outlier-trimmed energy + short-group damping), exact branch-and-bound DP Huffman sectioning, and complexity-driven TVBR/CBR/ABR/CVBR bit-reservoir rate controller with warm-start lambda/overhead predictors.

## From input file to AAC

- [AudioSource](../src/io/root.zig) reads WAV, RF64, Wave64 and FLAC from files or stdin as interleaved `f32`. [raw.zig](../src/io/raw.zig) has PCM conversion helpers. The CLI doesn't expose raw PCM input.
- [TagSet](../src/meta/tags.zig) carries supported FLAC Vorbis comments and picture data through to the MP4 muxer. The WAV reader skips metadata chunks.
- [Resampling](../src/resample/) uses one r8brain resampler per channel when the input and output rates differ.
- [mp4.zig](../src/mux/mp4.zig) uses L-SMASH for the AudioSpecificConfig, roll groups, gapless edit list, `iTunSMPB`, iTunes tags and artwork. [adts_raw.zig](../src/mux/adts_raw.zig) handles ADTS and raw AAC output.
- [args.zig](../src/cli/args.zig) parses options with zig-clap. [main.zig](../src/cli/main.zig) handles the batch loop and [ui.zig](../src/cli/ui.zig) handles progress reporting.

## Windows qaac compatibility

On Windows, `zig build compat` builds both DLLs. The default build includes them unless you pass `-Dcompat=false`.

- [CoreFoundation.dll](../src/compat/cf/root.zig) implements the reference-counted strings, numbers, collections and other CoreFoundation types qaac uses.
- [CoreAudioToolbox.dll](../src/compat/at/root.zig) exposes the AudioConverter and AudioFormat functions qaac needs. The [version resource](../res/CoreAudioToolbox.rc) reports `7.10.9.0` (US English, `0409`).

The AudioConverter wrapper handles callback input and uses r8brain if the sample rates differ. It passes PCM to `libpomaac.Encoder`, so Apple types stay in `src/compat/`.
