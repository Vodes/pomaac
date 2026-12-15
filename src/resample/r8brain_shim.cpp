#include "r8brain_shim.h"

#include "CDSPResampler.h"

#include <algorithm>
#include <climits>
#include <new>
#include <vector>

struct pomaac_r8b_resampler {
    uint8_t channels;
    size_t max_in_frames;
    std::vector<r8b::CDSPResampler24 *> resamplers;
    std::vector<double> in_scratch;
    std::vector<double *> out_ptrs;

    ~pomaac_r8b_resampler() {
        for (r8b::CDSPResampler24 *inst : resamplers) {
            delete inst;
        }
    }
};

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

    ctx->channels = channels;
    ctx->max_in_frames = max_in_frames;
    ctx->resamplers.reserve(channels);
    ctx->in_scratch.resize(max_in_frames);
    ctx->out_ptrs.resize(channels, nullptr);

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
        ctx->resamplers.push_back(inst);
    }
    return ctx;
}

void pomaac_r8b_destroy(pomaac_r8b_resampler *r) {
    delete r;
}

void pomaac_r8b_clear(pomaac_r8b_resampler *r) {
    if (!r) return;
    for (r8b::CDSPResampler24 *inst : r->resamplers) {
        inst->clear();
    }
}

double pomaac_r8b_latency_frac(const pomaac_r8b_resampler *r) {
    if (!r || r->resamplers.empty()) return 0.0;
    return r->resamplers[0]->getLatencyFrac();
}

size_t pomaac_r8b_latency_samples(const pomaac_r8b_resampler *r) {
    if (!r || r->resamplers.empty()) return 0;
    const int lat = r->resamplers[0]->getLatency();
    return lat > 0 ? static_cast<size_t>(lat) : 0;
}

size_t pomaac_r8b_in_len_before_out_start(const pomaac_r8b_resampler *r) {
    if (!r || r->resamplers.empty()) return 0;
    const int in_len = r->resamplers[0]->getInLenBeforeOutPos(0);
    return in_len > 0 ? static_cast<size_t>(in_len) : 0;
}

size_t pomaac_r8b_max_out_frames(const pomaac_r8b_resampler *r, size_t in_frames) {
    if (!r || r->resamplers.empty() || in_frames == 0 || in_frames > static_cast<size_t>(INT_MAX)) {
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
    if (!r || !in_pcm || !out_pcm || in_frames > r->max_in_frames) {
        return -1;
    }
    if (in_frames == 0) return 0;

    int out_frames = 0;
    const uint8_t ch_count = r->channels;

    for (uint8_t ch = 0; ch < ch_count; ++ch) {
        for (size_t i = 0; i < in_frames; ++i) {
            r->in_scratch[i] = static_cast<double>(in_pcm[i * ch_count + ch]);
        }
        double *op = nullptr;
        const int produced = r->resamplers[ch]->process(
            r->in_scratch.data(),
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

    if (static_cast<size_t>(out_frames) > out_cap_frames) {
        return -1;
    }

    for (int i = 0; i < out_frames; ++i) {
        for (uint8_t ch = 0; ch < ch_count; ++ch) {
            out_pcm[static_cast<size_t>(i) * ch_count + ch] = static_cast<float>(r->out_ptrs[ch][i]);
        }
    }

    return static_cast<int64_t>(out_frames);
}

int64_t pomaac_r8b_process_zeros_interleaved_f32(
    pomaac_r8b_resampler *r,
    size_t zero_in_frames,
    float *out_pcm,
    size_t out_cap_frames
) {
    if (!r || !out_pcm || zero_in_frames > r->max_in_frames) {
        return -1;
    }
    if (zero_in_frames == 0) return 0;

    int out_frames = 0;
    const uint8_t ch_count = r->channels;

    for (uint8_t ch = 0; ch < ch_count; ++ch) {
        std::fill_n(r->in_scratch.data(), zero_in_frames, 0.0);
        double *op = nullptr;
        const int produced = r->resamplers[ch]->process(
            r->in_scratch.data(),
            static_cast<int>(zero_in_frames),
            op
        );
        if (ch == 0) {
            out_frames = produced;
        } else if (produced != out_frames) {
            return -1;
        }
        r->out_ptrs[ch] = op;
    }

    if (static_cast<size_t>(out_frames) > out_cap_frames) {
        return -1;
    }

    for (int i = 0; i < out_frames; ++i) {
        for (uint8_t ch = 0; ch < ch_count; ++ch) {
            out_pcm[static_cast<size_t>(i) * ch_count + ch] = static_cast<float>(r->out_ptrs[ch][i]);
        }
    }

    return static_cast<int64_t>(out_frames);
}

} // extern "C"
