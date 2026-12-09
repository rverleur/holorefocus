"""Refocus a hologram from an IDE; edit the configuration below."""

import numpy as np

from holorefocus import Hologram


if __name__ == "__main__":
    # Replace this synthetic image with your real 2-D image and background.
    image = np.random.default_rng(0).random((256, 256), dtype=np.float32)
    background = None
    wavelength = 532e-9       # metres
    pixel_pitch = 1.07e-6     # metres per pixel
    depths = [0.005, 0.010, 0.015]  # metres
    device = "auto"           # CUDA, then MPS, then CPU
    projection_steps = 20
    projection_batch_size = 1

    # Construction prepares the spectrum and kernel for reuse.
    hologram = Hologram(
        image,
        wavelength=wavelength,
        pixel_pitch=pixel_pitch,
        background=background,
        device=device,
    )
    # Reuse the prepared object; NumPy output is ready for host-side inspection.
    stack = hologram.refocus(depths, output="numpy")
    projection = hologram.minimum_amplitude_projection(
        depths[0], depths[-1],
        steps=projection_steps,
        batch_size=projection_batch_size,
        output="numpy",
    )
    minimum_amplitude = projection[..., 0]
    depth_at_minimum = projection[..., 1]

    print(f"Device: {hologram.device}; padded FFT shape: {hologram.padded_shape}")
    print(f"Refocused stack: {stack.shape}; projection: {projection.shape}")
