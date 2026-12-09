#ifndef HOLOREFOCUS_H
#define HOLOREFOCUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HOLOREFOCUS_ABI_VERSION 1u
#define HOLOREFOCUS_OK 0
#define HOLOREFOCUS_INVALID_ARGUMENT 1
#define HOLOREFOCUS_RUNTIME_ERROR 2
#define HOLOREFOCUS_PANIC 3
#define HOLOREFOCUS_ROW_MAJOR 0u
#define HOLOREFOCUS_COLUMN_MAJOR 1u
#define HOLOREFOCUS_CPU 0u
#define HOLOREFOCUS_GPU 1u
#define HOLOREFOCUS_APODIZATION_NONE 0u
#define HOLOREFOCUS_APODIZATION_HANN 1u
#define HOLOREFOCUS_PAD_CONSTANT 0u
#define HOLOREFOCUS_PAD_REPLICATE 1u
#define HOLOREFOCUS_PAD_REFLECT 2u
#define HOLOREFOCUS_PAD_CIRCULAR 3u

typedef struct HolorefocusEngine HolorefocusEngine;
typedef struct HolorefocusOutput HolorefocusOutput;

typedef struct HolorefocusConfig {
    uint32_t abi_version;
    uint32_t struct_size;
    double wavelength;
    double pixel_pitch;
    double padding_factor;
    uint32_t use_next_power_of_two;
    uint32_t apodization;
    uint32_t padding_mode;
    float padding_value;
    uint32_t threads; /* zero lets Rayon choose the worker count */
    uint32_t device;
} HolorefocusConfig;

typedef struct HolorefocusInfo {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t device;
    uint32_t threads;
    size_t height;
    size_t width;
    size_t padded_height;
    size_t padded_width;
    char backend[32];
    char adapter[128];
    char strategy[256];
    char fft_strategy[128];
    char crop_strategy[128];
} HolorefocusInfo;

/* All data are real IEEE754 float32. Lengths count elements, not bytes.
 * C callers own input/output buffers; create copies its input. Output buffers
 * may have extra capacity but must hold at least height*width elements.
 * Pointer arguments must be valid/aligned for their stated lengths. Handles
 * must originate from this library and must not be used after destruction.
 * Calls on one engine are serialized; destruction must not race another call.
 * No Rust exception/panic crosses the ABI. Errors return a nonzero status.
 */
uint32_t holorefocus_abi_version(void);
const char *holorefocus_last_error(void); /* thread-local; valid until next call */
int32_t holorefocus_config_default(HolorefocusConfig *config);
int32_t holorefocus_create(const float *image, size_t image_len,
                          size_t height, size_t width, uint32_t layout,
                          const HolorefocusConfig *config,
                          HolorefocusEngine **engine);
/* Initialize info.abi_version and info.struct_size=sizeof(HolorefocusInfo)
 * before calling. A mismatched prefix is rejected before other fields are read
 * or written. The same prefix validation applies to create's config argument.
 */
int32_t holorefocus_info(HolorefocusEngine *engine, HolorefocusInfo *info);
int32_t holorefocus_refocus(HolorefocusEngine *engine, float depth,
                           float *output, size_t output_len, uint32_t layout);
/* GPU-only; includes actual GPU completion, with no output transfer to host. */
int32_t holorefocus_refocus_resident_wait(HolorefocusEngine *engine, float depth);
/* Optional resident result ownership, useful for clients needing delayed readback. */
int32_t holorefocus_refocus_resident(HolorefocusEngine *engine, float depth,
                                    HolorefocusOutput **output);
int32_t holorefocus_output_wait(HolorefocusOutput *output);
int32_t holorefocus_output_read(HolorefocusOutput *output, float *destination,
                               size_t destination_len, uint32_t layout);
int32_t holorefocus_output_destroy(HolorefocusOutput *output);
int32_t holorefocus_destroy(HolorefocusEngine *engine);

#ifdef __cplusplus
}
#endif
#endif
