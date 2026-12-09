// Optional native ATen/LibTorch implementation. No Python API or interpreter.
#include "holorefocus_torch.h"
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/version.h>
#ifdef __APPLE__
#include <torch/mps.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
thread_local char error_message[4096] = {};
std::mutex thread_configuration_mutex;
bool threads_configured = false;
uint32_t configured_threads = 0, configured_interop_threads = 0;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

template <typename Function> int32_t boundary(Function&& operation) noexcept {
    error_message[0] = '\0';
    try {
        c10::InferenceMode inference;
        operation();
        return 0;
    } catch (const std::invalid_argument& error) {
        std::snprintf(error_message, sizeof(error_message), "%s", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::snprintf(error_message, sizeof(error_message), "%s", error.what());
        return 2;
    } catch (...) {
        std::snprintf(error_message, sizeof(error_message), "Unknown native LibTorch exception");
        return 2;
    }
}

template <typename T> void pointer(const T* value) {
    require(value && reinterpret_cast<uintptr_t>(value) % alignof(T) == 0,
            "Expected a non-null, aligned pointer");
}

template <typename T> void header(const T* value) {
    pointer(value);
    uint32_t prefix[2];
    std::memcpy(prefix, value, sizeof(prefix));
    require(prefix[0] == HOLOREFOCUS_TORCH_ABI_VERSION && prefix[1] == sizeof(T),
            "LibTorch adapter ABI version or struct size mismatch");
}

size_t pixels(size_t height, size_t width) {
    require(height && width && height <= static_cast<size_t>(INT64_MAX) / width / 8,
            "Image dimensions are empty or too large");
    return height * width;
}

void layout(uint32_t value) {
    require(value <= HOLOREFOCUS_TORCH_COLUMN_MAJOR, "Invalid storage layout");
}

int64_t power_of_two(int64_t value) {
    int64_t result = 1;
    while (result < value) {
        require(result <= INT64_MAX / 2, "Padded dimension is too large");
        result *= 2;
    }
    return result;
}

void set_threads(const HolorefocusTorchConfig& config) {
    std::lock_guard<std::mutex> lock(thread_configuration_mutex);
    if (threads_configured) {
        require(configured_threads == config.threads && configured_interop_threads == config.interop_threads,
                "LibTorch thread settings are process-wide; all sessions must use the same values");
        return;
    }
    if (config.threads) at::set_num_threads(static_cast<int>(config.threads));
    if (config.interop_threads && at::get_num_interop_threads() != static_cast<int>(config.interop_threads))
        at::set_num_interop_threads(static_cast<int>(config.interop_threads));
    configured_threads = config.threads;
    configured_interop_threads = config.interop_threads;
    threads_configured = true;
}

void synchronize(uint32_t device) {
    if (device == HOLOREFOCUS_TORCH_GPU) {
#ifdef __APPLE__
        torch::mps::synchronize();
#else
        throw std::invalid_argument("This prototype's GPU backend requires Apple MPS");
#endif
    }
}

at::Tensor pad(const at::Tensor& image, int64_t left, int64_t right,
               int64_t top, int64_t bottom, const HolorefocusTorchConfig& config) {
    const char* modes[] = {"constant", "replicate", "reflect", "circular"};
    const std::optional<double> value = config.padding_mode == 0
        ? std::optional<double>(config.padding_value) : std::nullopt;
    return at::pad(image.unsqueeze(0).unsqueeze(0), {left, right, top, bottom},
                   modes[config.padding_mode], value).squeeze(0).squeeze(0);
}
} // namespace

struct HolorefocusTorchEngine {
    std::mutex mutex;
    HolorefocusTorchConfig config;
    int64_t height, width, padded_height, padded_width, top, left;
    at::Tensor spectrum, kernel, output;

    HolorefocusTorchEngine(const float* input, size_t h, size_t w, uint32_t order,
                          const HolorefocusTorchConfig& options)
        : config(options), height(static_cast<int64_t>(h)), width(static_cast<int64_t>(w)) {
        set_threads(config);
        auto device = at::Device(at::kCPU);
        if (config.device == HOLOREFOCUS_TORCH_GPU) {
#ifdef __APPLE__
            require(torch::mps::is_available(), "The linked LibTorch build has no available Apple MPS device");
            device = at::Device(at::kMPS);
#else
            require(false, "This prototype's GPU backend requires Apple MPS");
#endif
        }
        const auto cpu_options = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
        const auto tensor_options = cpu_options.device(device);
        const int64_t strides[] = {order == 0 ? width : 1, order == 0 ? 1 : height};
        // Copy borrowed MATLAB/C memory, restoring the same row-major input as Python.
        auto image = at::from_blob(const_cast<float*>(input), {height, width}, strides, cpu_options)
                         .contiguous().clone().to(device);
        image = at::clamp_min(image / at::ones({1, 1}, tensor_options), 0.0);
        if (config.apodization == HOLOREFOCUS_TORCH_APODIZATION_HANN) {
            auto y = at::hann_window(height, false, tensor_options);
            auto x = at::hann_window(width, false, tensor_options);
            image = image * (y.unsqueeze(1) * x.unsqueeze(0));
        }
        const double top_value = config.padding_factor * height;
        const double left_value = config.padding_factor * width;
        require(top_value <= (INT64_MAX - height) / 2 && left_value <= (INT64_MAX - width) / 2,
                "Padding dimensions overflow");
        top = static_cast<int64_t>(top_value);
        left = static_cast<int64_t>(left_value);
        image = pad(image, left, left, top, top, config);
        if (config.use_next_power_of_two) {
            image = pad(image, 0, power_of_two(image.size(1)) - image.size(1),
                        0, power_of_two(image.size(0)) - image.size(0), config);
        }
        padded_height = image.size(0);
        padded_width = image.size(1);
        spectrum = at::fft_fft2(image);
        const auto fy = at::fft_fftfreq(padded_height, config.pixel_pitch, tensor_options).unsqueeze(1);
        const auto fx = at::fft_fftfreq(padded_width, config.pixel_pitch, tensor_options).unsqueeze(0);
        auto term = 1.0 - at::pow(config.wavelength * fx, 2) - at::pow(config.wavelength * fy, 2);
        const double wave_number = 2.0 * std::acos(-1.0) / config.wavelength;
        kernel = at::sqrt(term.to(at::kComplexFloat)) * c10::Scalar(c10::complex<double>(0.0, -wave_number));
        if (config.first_axis == 1 && config.contiguous_fft) {
            spectrum = spectrum.transpose(0, 1).contiguous().transpose(0, 1);
            kernel = kernel.transpose(0, 1).contiguous().transpose(0, 1);
        }
        synchronize(config.device);
    }

    void refocus(float depth) {
        require(std::isfinite(depth), "Depth must be finite");
        const bool y_first = config.first_axis == 1;
        const bool transposed = y_first && config.contiguous_fft;
        auto s = transposed ? spectrum.transpose(0, 1) : spectrum;
        auto k = transposed ? kernel.transpose(0, 1) : kernel;
        const auto depths = at::full({1, 1, 1}, depth, spectrum.options().dtype(at::kFloat));
        auto propagated = s.unsqueeze(0) * at::exp(k.unsqueeze(0) * depths);
        auto field = at::fft_ifft(propagated, std::nullopt, y_first && !transposed ? -2 : -1, "backward");
        if (transposed) field = field.slice(-1, top, top + height);
        else if (y_first) field = field.slice(-2, top, top + height);
        else field = field.slice(-1, left, left + width);
        if (config.contiguous_fft) {
            field = field.transpose(-2, -1).contiguous();
            field = at::fft_ifft(field, std::nullopt, -1, "backward");
            if (!y_first) field = field.transpose(-2, -1);
        } else {
            field = at::fft_ifft(field, std::nullopt, y_first ? -1 : -2, "backward");
        }
        field = y_first ? field.slice(-1, left, left + width) : field.slice(-2, top, top + height);
        output = at::abs(field).select(0, 0);
    }
};

extern "C" {
uint32_t holorefocus_torch_abi_version(void) { return HOLOREFOCUS_TORCH_ABI_VERSION; }
const char* holorefocus_torch_last_error(void) { return error_message; }

int32_t holorefocus_torch_config_default(HolorefocusTorchConfig* config) {
    return boundary([&] {
        pointer(config);
        *config = {HOLOREFOCUS_TORCH_ABI_VERSION, sizeof(*config), 532e-9, 1.07e-6, 1.0,
                   1, 1, 1, 0.0f, 12, HOLOREFOCUS_TORCH_CPU, 1, 0, 0};
    });
}

int32_t holorefocus_torch_create(const float* image, size_t length, size_t height, size_t width,
                                uint32_t order, const HolorefocusTorchConfig* config,
                                HolorefocusTorchEngine** output) {
    return boundary([&] {
        pointer(output); *output = nullptr;
        pointer(image); header(config); layout(order);
        require(length == pixels(height, width), "Input length must equal height*width");
        require(config->device <= 1 && config->apodization <= 1 && config->padding_mode <= 3 &&
                config->first_axis <= 1 && config->contiguous_fft <= 1 && config->use_next_power_of_two <= 1,
                "Invalid device, FFT, padding or apodization option");
        require(std::isfinite(config->wavelength) && config->wavelength > 0 &&
                std::isfinite(config->pixel_pitch) && config->pixel_pitch > 0 &&
                std::isfinite(config->padding_factor) && config->padding_factor >= 0 &&
                std::isfinite(config->padding_value), "Invalid optical or padding parameters");
        require(config->threads <= INT32_MAX && config->interop_threads <= INT32_MAX,
                "Thread counts are too large");
        *output = new HolorefocusTorchEngine(image, height, width, order, *config);
    });
}

int32_t holorefocus_torch_info(HolorefocusTorchEngine* engine, HolorefocusTorchInfo* info) {
    return boundary([&] {
        pointer(engine); header(info);
        std::lock_guard<std::mutex> lock(engine->mutex);
        HolorefocusTorchInfo result{};
        result.abi_version = HOLOREFOCUS_TORCH_ABI_VERSION; result.struct_size = sizeof(result);
        result.device = engine->config.device; result.threads = at::get_num_threads();
        result.height = engine->height; result.width = engine->width;
        result.padded_height = engine->padded_height; result.padded_width = engine->padded_width;
        std::snprintf(result.backend, sizeof(result.backend), "LibTorch %s", TORCH_VERSION);
        std::snprintf(result.adapter, sizeof(result.adapter), "%s", result.device ? "Apple MPS" : "CPU");
        std::snprintf(result.strategy, sizeof(result.strategy), "cached spectrum; exact cropped separable inverse FFT");
        std::snprintf(result.fft_strategy, sizeof(result.fft_strategy), "%s-first; %s FFT",
                      engine->config.first_axis ? "y" : "x", engine->config.contiguous_fft ? "contiguous" : "strided");
        std::snprintf(result.crop_strategy, sizeof(result.crop_strategy), "crop transformed axis before second inverse FFT");
        *info = result;
    });
}

int32_t holorefocus_torch_refocus(HolorefocusTorchEngine* engine, float depth,
                                 float* output, size_t length, uint32_t order) {
    return boundary([&] {
        pointer(engine); pointer(output); layout(order);
        std::lock_guard<std::mutex> lock(engine->mutex);
        require(length >= pixels(engine->height, engine->width), "Output buffer is too small");
        engine->refocus(depth);
        auto host = engine->output.to(at::kCPU);
        const int64_t strides[] = {order == 0 ? engine->width : 1, order == 0 ? 1 : engine->height};
        auto destination = at::from_blob(output, {engine->height, engine->width}, strides,
                                        at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
        destination.copy_(host);
        synchronize(engine->config.device);
    });
}

int32_t holorefocus_torch_refocus_resident_wait(HolorefocusTorchEngine* engine, float depth) {
    return boundary([&] {
        pointer(engine);
        std::lock_guard<std::mutex> lock(engine->mutex);
        require(engine->config.device == HOLOREFOCUS_TORCH_GPU, "Resident output requires an MPS engine");
        engine->refocus(depth);
        synchronize(engine->config.device);
    });
}

int32_t holorefocus_torch_destroy(HolorefocusTorchEngine* engine) {
    return boundary([&] { delete engine; });
}
} // extern C
