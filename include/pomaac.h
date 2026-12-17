#ifndef POMAAC_H
#define POMAAC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define POMAAC_VERSION_MAJOR 0
#define POMAAC_VERSION_MINOR 1
#define POMAAC_VERSION_PATCH 0

#if defined(_WIN32) && defined(POMAAC_SHARED)
#  if defined(POMAAC_BUILDING)
#    define POMAAC_API __declspec(dllexport)
#  else
#    define POMAAC_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define POMAAC_API __attribute__((visibility("default")))
#else
#  define POMAAC_API
#endif

typedef struct pomaac_encoder pomaac_encoder;

typedef enum pomaac_status {
    POMAAC_OK = 0,
    POMAAC_NEED_MORE_INPUT = 1,
    POMAAC_END_OF_STREAM = 2,
    POMAAC_ERR_INVALID_ARG = -1,
    POMAAC_ERR_UNSUPPORTED_CONFIG = -2,
    POMAAC_ERR_BUFFER_TOO_SMALL = -3,
    POMAAC_ERR_OUT_OF_MEMORY = -4,
    POMAAC_ERR_INVALID_STATE = -5,
    POMAAC_ERR_INTERNAL = -6
} pomaac_status;

typedef enum pomaac_profile {
    POMAAC_PROFILE_AAC_LC = 2,      /* ISO/IEC 14496-3 Audio Object Type 2 */
    POMAAC_PROFILE_HE_AAC_V1 = 5,   /* Reserved future SBR seam */
    POMAAC_PROFILE_HE_AAC_V2 = 29   /* Reserved future SBR+PS seam */
} pomaac_profile;

typedef enum pomaac_bitrate_mode {
    POMAAC_MODE_CBR = 0,
    POMAAC_MODE_ABR = 1,
    POMAAC_MODE_CVBR = 2,
    POMAAC_MODE_TVBR = 3
} pomaac_bitrate_mode;

typedef enum pomaac_output_format {
    POMAAC_OUTPUT_RAW = 0,  /* Raw AAC access units (for MP4/M4A muxing) */
    POMAAC_OUTPUT_ADTS = 1  /* 7-byte ADTS header + raw AAC access unit */
} pomaac_output_format;

typedef enum pomaac_channel_layout {
    POMAAC_LAYOUT_AUTO = 0,          /* Infer canonical MPEG layout from channel count */
    POMAAC_LAYOUT_MONO = 1,          /* C */
    POMAAC_LAYOUT_STEREO = 2,        /* L R */
    POMAAC_LAYOUT_3_0 = 3,           /* C L R */
    POMAAC_LAYOUT_4_0 = 4,           /* C L R Cs */
    POMAAC_LAYOUT_5_0 = 5,           /* C L R Ls Rs */
    POMAAC_LAYOUT_5_1 = 6,           /* C L R Ls Rs LFE */
    POMAAC_LAYOUT_7_1_B = 7,         /* C L R Ls Rs LFE Rls Rrs (MPEG cfg 7) */
    POMAAC_LAYOUT_QUAD = 8,          /* L R Ls Rs (PCE) */
    POMAAC_LAYOUT_6_0 = 9,           /* C L R Ls Rs Cs (PCE) */
    POMAAC_LAYOUT_6_1 = 10,          /* C L R Ls Rs Cs LFE (PCE) */
    POMAAC_LAYOUT_7_0 = 11,          /* C L R Ls Rs Rls Rrs (PCE) */
    POMAAC_LAYOUT_7_1_REAR = 12,     /* C L R Ls Rs Rls Rrs LFE (PCE) */
    POMAAC_LAYOUT_OCTAGONAL = 13     /* C L R Ls Rs Rls Rrs Cs (PCE) */
} pomaac_channel_layout;

typedef struct pomaac_config {
    uint32_t struct_size;
    uint32_t sample_rate;       /* Canonical AAC-LC rates: 8000..48000 Hz */
    uint8_t channels;           /* 1..8 */
    uint8_t channel_layout;     /* pomaac_channel_layout */
    uint8_t profile;            /* pomaac_profile */
    uint8_t bitrate_mode;       /* pomaac_bitrate_mode */
    uint32_t bitrate_bps;       /* Target bitrate in bits/sec (CBR/ABR/CVBR) */
    float vbr_quality;          /* 0.0..10.0 for TVBR (default: 7.0) */
    uint8_t fast;               /* 0 = max quality (default), 1 = faster encoding */
    uint8_t output_format;      /* pomaac_output_format */
    uint8_t threads;            /* 0 = auto (default), 1 = single-threaded, 2+ = explicit (clamped to min(channels, 8)) */
    uint8_t reserved;           /* Must be 0 */
    uint32_t cutoff_hz;         /* 0 = auto (default), or lowpass cutoff in Hz (>= 1000, clamped to Nyquist) */
} pomaac_config;

typedef struct pomaac_stream_info {
    uint32_t encoder_delay_samples; /* Priming delay in samples per channel (e.g. 2112) */
    uint32_t frame_size_samples;    /* Samples per channel per access unit (1024 for AAC-LC) */
    uint32_t max_packet_bytes;      /* Upper bound for caller output packet buffer */
    uint32_t sample_rate;
    uint8_t channels;
    uint8_t profile;
    uint8_t reserved[2];
} pomaac_stream_info;

typedef struct pomaac_finish_stats {
    uint64_t total_input_samples;   /* Exact input PCM frames pushed per channel */
    uint32_t encoder_delay_samples; /* Leading priming samples per channel */
    uint32_t padding_samples;       /* Trailing zero-padding samples per channel */
    uint64_t total_packets;         /* Total AAC access units produced */
} pomaac_finish_stats;

POMAAC_API const char *pomaac_version_string(void);
POMAAC_API const char *pomaac_status_string(pomaac_status status);

POMAAC_API pomaac_status pomaac_config_init_default(pomaac_config *cfg);
POMAAC_API pomaac_status pomaac_encoder_create(const pomaac_config *cfg, pomaac_encoder **out);
POMAAC_API void pomaac_encoder_destroy(pomaac_encoder *enc);
POMAAC_API pomaac_status pomaac_encoder_reset(pomaac_encoder *enc);

POMAAC_API pomaac_status pomaac_encoder_get_stream_info(
    const pomaac_encoder *enc,
    pomaac_stream_info *out
);

POMAAC_API pomaac_status pomaac_encoder_get_asc(
    const pomaac_encoder *enc,
    uint8_t *buf,
    size_t *io_len
);

POMAAC_API pomaac_status pomaac_encoder_push_f32_interleaved(
    pomaac_encoder *enc,
    const float *pcm,
    size_t frames
);

POMAAC_API pomaac_status pomaac_encoder_push_f32_planar(
    pomaac_encoder *enc,
    const float *const *planes,
    size_t frames
);

POMAAC_API pomaac_status pomaac_encoder_flush(pomaac_encoder *enc);

POMAAC_API pomaac_status pomaac_encoder_pull_packet(
    pomaac_encoder *enc,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len,
    uint64_t *out_pts_samples
);

POMAAC_API pomaac_status pomaac_encoder_get_finish_stats(
    const pomaac_encoder *enc,
    pomaac_finish_stats *out
);

#ifdef __cplusplus
}
#endif

#endif /* POMAAC_H */
