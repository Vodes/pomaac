#include "r8brain_shim.h"

#include "CDSPResampler.h"

#include <algorithm>
#include <climits>
#include <new>

struct pomaac_r8b_resampler {
    uint8_t channels;
    size_t max_in_frames;
    r8b::CDSPResampler24 *resamplers[8];
    double *in_scratch;
    double *out_ptrs[8];

    pomaac_r8b_resampler() : channels(0), max_in_frames(0), in_scratch(nullptr) {
        for (size_t i = 0; i < 8; ++i) {
            resamplers[i] = nullptr;
            out_ptrs[i] = nullptr;
        }
    }

    ~pomaac_r8b_resampler() {
        for (size_t i = 0; i < 8; ++i) {
            delete resamplers[i];
        }
        delete[] in_scratch;
    }
};

static int64_t process_interleaved_impl(
    pomaac_r8b_resampler *r,
    const float *in_pcm,
    size_t in_frames,
    float *out_pcm,
    size_t out_cap_frames
) {
    if (!r || !out_pcm || in_frames > r->max_in_frames) {
        return -1;
    }
    if (in_frames == 0) return 0;

    int out_frames = 0;
    const uint8_t ch_count = r->channels;

    for (uint8_t ch = 0; ch < ch_count; ++ch) {
        double *__restrict dst = r->in_scratch;
        if (in_pcm != nullptr) {
            if (ch_count == 1) {
                const float *__restrict src = in_pcm;
                for (size_t i = 0; i < in_frames; ++i) {
                    dst[i] = static_cast<double>(src[i]);
                }
            } else if (ch_count == 2) {
                const float *__restrict src = in_pcm + ch;
                for (size_t i = 0; i < in_frames; ++i) {
                    dst[i] = static_cast<double>(src[i * 2]);
                }
            } else {
                const float *__restrict src = in_pcm + ch;
                for (size_t i = 0; i < in_frames; ++i) {
                    dst[i] = static_cast<double>(src[i * ch_count]);
                }
            }
        } else {
            std::fill_n(dst, in_frames, 0.0);
        }
        double *op = nullptr;
        const int produced = r->resamplers[ch]->process(
            dst,
            static_cast<int>(in_frames),
            op
        );
        if (ch == 0) {
            out_frames = produced;
        } else if (produced != out_frames) {
            return -1;
        }
        r->out_ptrs[ch] = op;
    }

    if (out_frames < 0 || static_cast<size_t>(out_frames) > out_cap_frames) {
        return -1;
    }

    const size_t n_out = static_cast<size_t>(out_frames);
    if (ch_count == 1) {
        const double *__restrict p0 = r->out_ptrs[0];
        float *__restrict dst = out_pcm;
        for (size_t i = 0; i < n_out; ++i) {
            dst[i] = static_cast<float>(p0[i]);
        }
    } else if (ch_count == 2) {
        const double *__restrict p0 = r->out_ptrs[0];
        const double *__restrict p1 = r->out_ptrs[1];
        float *__restrict dst = out_pcm;
        for (size_t i = 0; i < n_out; ++i) {
            dst[i * 2] = static_cast<float>(p0[i]);
            dst[i * 2 + 1] = static_cast<float>(p1[i]);
        }
    } else {
        for (size_t i = 0; i < n_out; ++i) {
            for (uint8_t ch = 0; ch < ch_count; ++ch) {
                out_pcm[i * ch_count + ch] = static_cast<float>(r->out_ptrs[ch][i]);
            }
        }
    }

    return static_cast<int64_t>(out_frames);
}

extern "C" {

pomaac_r8b_resampler *pomaac_r8b_create(
    double src_rate,
    double dst_rate,
    size_t max_in_frames,
    uint8_t channels
) {
    if (src_rate <= 0.0 || dst_rate <= 0.0 || max_in_frames == 0 ||
        max_in_frames > static_cast<size_t>(INT_MAX) || channels == 0 || channels > 8) {
        return nullptr;
    }

    pomaac_r8b_resampler *ctx = new (std::nothrow) pomaac_r8b_resampler();
    if (!ctx) return nullptr;

    ctx->in_scratch = new (std::nothrow) double[max_in_frames];
    if (!ctx->in_scratch) {
        delete ctx;
        return nullptr;
    }

    ctx->channels = channels;
    ctx->max_in_frames = max_in_frames;

    for (uint8_t ch = 0; ch < channels; ++ch) {
        r8b::CDSPResampler24 *inst = new (std::nothrow) r8b::CDSPResampler24(
            src_rate,
            dst_rate,
            static_cast<int>(max_in_frames)
        );
        if (!inst) {
            delete ctx;
            return nullptr;
        }
        ctx->resamplers[ch] = inst;
    }
    return ctx;
}

void pomaac_r8b_destroy(pomaac_r8b_resampler *r) {
    delete r;
}

void pomaac_r8b_clear(pomaac_r8b_resampler *r) {
    if (!r) return;
    for (uint8_t ch = 0; ch < r->channels; ++ch) {
        if (r->resamplers[ch]) {
            r->resamplers[ch]->clear();
        }
    }
}

double pomaac_r8b_latency_frac(const pomaac_r8b_resampler *r) {
    if (!r || r->channels == 0 || !r->resamplers[0]) return 0.0;
    return r->resamplers[0]->getLatencyFrac();
}

size_t pomaac_r8b_latency_samples(const pomaac_r8b_resampler *r) {
    if (!r || r->channels == 0 || !r->resamplers[0]) return 0;
    const int lat = r->resamplers[0]->getLatency();
    return lat > 0 ? static_cast<size_t>(lat) : 0;
}

size_t pomaac_r8b_in_len_before_out_start(const pomaac_r8b_resampler *r) {
    if (!r || r->channels == 0 || !r->resamplers[0]) return 0;
    const int in_len = r->resamplers[0]->getInLenBeforeOutPos(0);
    return in_len > 0 ? static_cast<size_t>(in_len) : 0;
}

size_t pomaac_r8b_max_out_frames(const pomaac_r8b_resampler *r, size_t in_frames) {
    if (!r || r->channels == 0 || !r->resamplers[0] || in_frames == 0 || in_frames > static_cast<size_t>(INT_MAX)) {
        return 0;
    }
    const int out_len = r->resamplers[0]->getMaxOutLen(static_cast<int>(in_frames));
    return out_len > 0 ? static_cast<size_t>(out_len) : 0;
}

int64_t pomaac_r8b_process_interleaved_f32(
    pomaac_r8b_resampler *r,
    const float *in_pcm,
    size_t in_frames,
    float *out_pcm,
    size_t out_cap_frames
) {
    if (!in_pcm) return -1;
    return process_interleaved_impl(r, in_pcm, in_frames, out_pcm, out_cap_frames);
}

int64_t pomaac_r8b_process_zeros_interleaved_f32(
    pomaac_r8b_resampler *r,
    size_t zero_in_frames,
    float *out_pcm,
    size_t out_cap_frames
) {
    return process_interleaved_impl(r, nullptr, zero_in_frames, out_pcm, out_cap_frames);
}

} // extern "C"
