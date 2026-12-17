#include "pomaac.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            fprintf(stderr, "c_abi_smoke FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

int main(void) {
    CHECK(strcmp(pomaac_version_string(), "0.1.0") == 0);
    CHECK(strcmp(pomaac_status_string(POMAAC_OK), "ok") == 0);

    pomaac_config cfg;
    CHECK(pomaac_config_init_default(&cfg) == POMAAC_OK);
    CHECK(cfg.vbr_quality == 7.0f);
    CHECK(cfg.threads == 0);
    CHECK(cfg.cutoff_hz == 0);
    cfg.sample_rate = 48000;
    cfg.channels = 2;
    cfg.output_format = POMAAC_OUTPUT_RAW;

    pomaac_encoder *enc = NULL;
    CHECK(pomaac_encoder_create(&cfg, &enc) == POMAAC_OK);
    CHECK(enc != NULL);

    pomaac_stream_info info;
    CHECK(pomaac_encoder_get_stream_info(enc, &info) == POMAAC_OK);
    CHECK(info.encoder_delay_samples == 2112);
    CHECK(info.frame_size_samples == 1024);
    CHECK(info.sample_rate == 48000);
    CHECK(info.channels == 2);

    uint8_t asc[16];
    size_t asc_len = sizeof(asc);
    CHECK(pomaac_encoder_get_asc(enc, asc, &asc_len) == POMAAC_OK);
    CHECK(asc_len == 2);
    CHECK(asc[0] == 0x11 && asc[1] == 0x90);

    float pcm[1024 * 2];
    memset(pcm, 0, sizeof(pcm));
    uint8_t pkt[2048];
    uint64_t total_pkts = 0;

    for (int i = 0; i < 3; ++i) {
        CHECK(pomaac_encoder_push_f32_interleaved(enc, pcm, 1024) == POMAAC_OK);
        for (;;) {
            size_t len = 0;
            uint64_t pts = 0;
            pomaac_status st = pomaac_encoder_pull_packet(enc, pkt, sizeof(pkt), &len, &pts);
            if (st == POMAAC_NEED_MORE_INPUT) break;
            CHECK(st == POMAAC_OK);
            CHECK(len > 0);
            ++total_pkts;
        }
    }

    CHECK(pomaac_encoder_flush(enc) == POMAAC_OK);
    for (;;) {
        size_t len = 0;
        uint64_t pts = 0;
        pomaac_status st = pomaac_encoder_pull_packet(enc, pkt, sizeof(pkt), &len, &pts);
        if (st == POMAAC_END_OF_STREAM) break;
        CHECK(st == POMAAC_OK);
        CHECK(len > 0);
        ++total_pkts;
    }

    pomaac_finish_stats stats;
    CHECK(pomaac_encoder_get_finish_stats(enc, &stats) == POMAAC_OK);
    CHECK(stats.total_input_samples == 3072);
    CHECK(stats.encoder_delay_samples == 2112);
    CHECK(stats.total_packets == total_pkts);
    CHECK(stats.total_packets * 1024ULL ==
          (uint64_t)stats.encoder_delay_samples + stats.total_input_samples + stats.padding_samples);

    pomaac_encoder_destroy(enc);
    return 0;
}
