"""Exact cropped inverse FFT using stock PyTorch operations.

This experiment reuses unchanged preparation from python_reference. It prunes
only spatial coordinates after their inverse transform, never frequencies.
PyTorch owns FFT stage planning; this module does not implement custom shaders.
"""

from __future__ import annotations

import torch

if __package__:
    from .benchmark_refocus import _reference_class
else:
    from benchmark_refocus import _reference_class


class Hologram(_reference_class()):
    """Reference API with separable inverse FFTs and optional exact pruning."""

    def __init__(
        self, *args, fft_strategy="pruned", first_axis="x",
        contiguous_fft=False, **kwargs,
    ):
        if fft_strategy not in {"pruned", "separable_full"}:
            raise ValueError("fft_strategy must be 'pruned' or 'separable_full'")
        if first_axis not in {"y", "x"}:
            raise ValueError("first_axis must be 'y' or 'x'")
        self.fft_strategy = fft_strategy
        self.first_axis = first_axis
        self.contiguous_fft = contiguous_fft
        self._layout_prepared = False
        # The reference constructor calls our refocus, including layout setup.
        super().__init__(*args, **kwargs)

    @property
    def optimization_info(self):
        region = self.crop_region
        return {
            "fft_strategy": self.fft_strategy,
            "first_axis": self.first_axis,
            "contiguous_fft": self.contiguous_fft,
            "second_axis_transforms": (
                region.height if self.first_axis == "y" else region.width
            ) if self.fft_strategy == "pruned" else (
                self.padded_shape[0] if self.first_axis == "y" else self.padded_shape[1]
            ),
            "fft_implementation": "stock torch.fft.ifft; backend controls internal stage fusion",
        }

    def _refocus_cropped_stack(self, depths):
        if not self._layout_prepared:
            if self.first_axis == "y" and self.contiguous_fft:
                # Preserve public (height, width) views without retaining a
                # duplicate spectrum/kernel allocation. Last-axis views below
                # are contiguous and layout conversion is paid only once.
                self.spectrum = self.spectrum.mT.contiguous().mT
                self.unit_kernel = self.unit_kernel.mT.contiguous().mT
            self._layout_prepared = True

        depths = depths.reshape(-1, 1, 1)
        region = self.crop_region
        y_first = self.first_axis == "y"
        transposed = y_first and self.contiguous_fft
        spectrum = self.spectrum.mT if transposed else self.spectrum
        kernel = self.unit_kernel.mT if transposed else self.unit_kernel
        propagated = spectrum.unsqueeze(0) * torch.exp(kernel.unsqueeze(0) * depths)
        first_dim = -2 if y_first and not transposed else -1
        field = torch.fft.ifft(propagated, dim=first_dim, norm="backward")
        if self.fft_strategy == "pruned":
            if transposed:
                field = field[..., region.top:region.bottom]
            elif y_first:
                field = field[..., region.top:region.bottom, :]
            else:
                field = field[..., region.left:region.right]
        if self.contiguous_fft:
            field = field.mT.contiguous()
            field = torch.fft.ifft(field, dim=-1, norm="backward")
            # y-first now has natural (height, width) layout; x-first is (W,H).
            if not y_first:
                field = field.mT
        else:
            field = torch.fft.ifft(field, dim=-1 if y_first else -2, norm="backward")
        if self.fft_strategy == "separable_full":
            field = field[..., region.top:region.bottom, region.left:region.right]
        elif y_first:
            field = field[..., region.left:region.right]
        else:
            field = field[..., region.top:region.bottom, :]
        # Magnitude only needs the final crop, not the padded FFT domain.
        return torch.abs(field)

    def refocus(self, depth):
        self.current_depths = self._coerce_depths(depth)
        output = self._refocus_cropped_stack(self.current_depths)
        self.refocused_hologram = output[0] if self.current_depths.numel() == 1 else output
        return self.refocused_hologram

    def minimum_amplitude_projection(self, min_depth, max_depth, *, steps=1000, batch_size=10):
        """Use the cropped transform while preserving reference reduction semantics."""
        if steps < 1 or batch_size < 1:
            raise ValueError("steps and batch_size must be at least 1")
        depths = torch.linspace(min_depth, max_depth, steps, device=self.device, dtype=torch.float32)
        minimum = torch.full(self.original_shape, float("inf"), device=self.device, dtype=torch.float32)
        minimum_depth = torch.zeros(self.original_shape, device=self.device, dtype=torch.float32)
        for batch in depths.split(batch_size):
            values, indices = self._refocus_cropped_stack(batch).min(dim=0)
            update = values < minimum
            minimum = torch.where(update, values, minimum)
            minimum_depth = torch.where(update, batch[indices], minimum_depth)
        self.minimum_projection = torch.stack((minimum, minimum_depth), dim=-1).detach().cpu().numpy()
        return self.minimum_projection
