#ifndef HOLOREFOCUS_TORCH_H
#define HOLOREFOCUS_TORCH_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define HOLOREFOCUS_TORCH_API __declspec(dllexport)
#else
#define HOLOREFOCUS_TORCH_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define HOLOREFOCUS_TORCH_ABI_VERSION 1u
#define HOLOREFOCUS_TORCH_OK 0
#define HOLOREFOCUS_TORCH_ROW_MAJOR 0u
#define HOLOREFOCUS_TORCH_COLUMN_MAJOR 1u
#define HOLOREFOCUS_TORCH_CPU 0u
#define HOLOREFOCUS_TORCH_GPU 1u /* Apple MPS in this optional prototype */
#define HOLOREFOCUS_TORCH_APODIZATION_NONE 0u
#define HOLOREFOCUS_TORCH_APODIZATION_HANN 1u
#define HOLOREFOCUS_TORCH_PAD_CONSTANT 0u
#define HOLOREFOCUS_TORCH_PAD_REPLICATE 1u
#define HOLOREFOCUS_TORCH_PAD_REFLECT 2u
#define HOLOREFOCUS_TORCH_PAD_CIRCULAR 3u

typedef struct HolorefocusTorchEngine HolorefocusTorchEngine;
typedef struct HolorefocusTorchConfig {
    uint32_t abi_version, struct_size;
    double wavelength, pixel_pitch, padding_factor;
    uint32_t use_next_power_of_two, apodization, padding_mode;
    float padding_value;
    uint32_t threads, device, interop_threads;
    uint32_t first_axis; /* 0 = x, 1 = y */
    uint32_t contiguous_fft; /* make the next transform's axis contiguous */
} HolorefocusTorchConfig;

typedef struct HolorefocusTorchInfo {
    uint32_t abi_version, struct_size, device, threads;
    size_t height, width, padded_height, padded_width;
    char backend[64], adapter[128], strategy[256], fft_strategy[128], crop_strategy[128];
} HolorefocusTorchInfo;

/* Caller owns all numeric buffers. Create copies input before returning.
 * Lengths are float32 elements; pointers must be valid/aligned for those lengths.
 * Layout changes storage order, never logical (height,width) dimensions.
 * Handles must be live and destruction must not race any call. Engine calls
 * are serialized. Outputs belong to the caller; resident output stays in engine.
 * Initialize info.abi_version and info.struct_size before querying info.
 * Nonzero status reports an error through thread-local last_error; no C++
 * exception crosses this boundary. Thread settings are process-wide and must
 * agree across engine instances. This prototype has no background-frame API.
 */
HOLOREFOCUS_TORCH_API uint32_t holorefocus_torch_abi_version(void);
HOLOREFOCUS_TORCH_API const char *holorefocus_torch_last_error(void);
HOLOREFOCUS_TORCH_API int32_t holorefocus_torch_config_default(HolorefocusTorchConfig *config);
HOLOREFOCUS_TORCH_API int32_t holorefocus_torch_create(
    const float *image, size_t image_len, size_t height, size_t width, uint32_t layout,
    const HolorefocusTorchConfig *config, HolorefocusTorchEngine **output);
HOLOREFOCUS_TORCH_API int32_t holorefocus_torch_info(
    HolorefocusTorchEngine *engine, HolorefocusTorchInfo *info);
HOLOREFOCUS_TORCH_API int32_t holorefocus_torch_refocus(
    HolorefocusTorchEngine *engine, float depth, float *output, size_t output_len, uint32_t layout);
/* Compute and synchronize without downloading the retained image. */
HOLOREFOCUS_TORCH_API int32_t holorefocus_torch_refocus_resident_wait(
    HolorefocusTorchEngine *engine, float depth);
HOLOREFOCUS_TORCH_API int32_t holorefocus_torch_destroy(HolorefocusTorchEngine *engine);

#ifdef __cplusplus
}
#endif
#endif
