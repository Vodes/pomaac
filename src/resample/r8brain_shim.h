#ifndef POMAAC_R8BRAIN_SHIM_H
#define POMAAC_R8BRAIN_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pomaac_r8b_resampler pomaac_r8b_resampler;

pomaac_r8b_resampler *pomaac_r8b_create(
    double src_rate,
    double dst_rate,
    size_t max_in_frames,
    uint8_t channels
);

void pomaac_r8b_destroy(pomaac_r8b_resampler *r);
void pomaac_r8b_clear(pomaac_r8b_resampler *r);
double pomaac_r8b_latency_frac(const pomaac_r8b_resampler *r);
size_t pomaac_r8b_latency_samples(const pomaac_r8b_resampler *r);
size_t pomaac_r8b_in_len_before_out_start(const pomaac_r8b_resampler *r);
size_t pomaac_r8b_max_out_frames(const pomaac_r8b_resampler *r, size_t in_frames);

/* Processes interleaved f32 input (`in_frames * channels`) into interleaved f32
 * output (`out_cap_frames * channels`). Returns output frames written, or -1 on error. */
int64_t pomaac_r8b_process_interleaved_f32(
    pomaac_r8b_resampler *r,
    const float *in_pcm,
    size_t in_frames,
    float *out_pcm,
    size_t out_cap_frames
);

/* Feeds `zero_in_frames` silent input frames into each channel to drain filter tail.
 * Returns output frames written, or -1 on error. */
int64_t pomaac_r8b_process_zeros_interleaved_f32(
    pomaac_r8b_resampler *r,
    size_t zero_in_frames,
    float *out_pcm,
    size_t out_cap_frames
);

#ifdef __cplusplus
}
#endif

#endif /* POMAAC_R8BRAIN_SHIM_H */
