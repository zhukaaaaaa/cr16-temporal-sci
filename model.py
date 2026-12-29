"""Standalone CR16 temporal reconstruction model extracted from the research training scripts."""
from typing import Dict

import torch
from torch import Tensor, nn

CR = 16
TEMPORAL_WIDTH = 32
TEMPORAL_BLOCKS = 3


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value + self.layers(value)


class CR16TemporalNullspaceMVP(nn.Module):
    """Explicit [B,C,T,H,W] predictor with unchanged analytical physics."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = float(eps)
        self.network = nn.Sequential(
            nn.Conv3d(2, TEMPORAL_WIDTH, 3, padding=1),
            nn.ReLU(inplace=True),
            *[TemporalResidualBlock(TEMPORAL_WIDTH) for _ in range(TEMPORAL_BLOCKS)],
            nn.Conv3d(TEMPORAL_WIDTH, 1, 3, padding=1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_components(
        self, measurement: Tensor, phi: Tensor, enforce_invariant: bool = True
    ) -> Dict[str, Tensor]:
        phi = self.expand_phi(phi, measurement.shape[0])
        phi_s = torch.sum(phi, dim=1, keepdim=True)
        if torch.any(phi_s <= 0):
            raise ValueError("real phi_s contains non-positive pixels")
        x_base = (measurement.unsqueeze(1) / phi_s).expand(-1, CR, -1, -1)
        baseline_measurement = self.measure(x_base, phi)

        # [B,2,T,H,W], with time explicitly represented as the volume depth.
        input_volume = torch.stack((x_base, phi), dim=1)
        raw_delta_volume = self.network(input_volume)
        if raw_delta_volume.shape != (
            measurement.shape[0], 1, CR, measurement.shape[-2], measurement.shape[-1]
        ):
            raise RuntimeError(f"unexpected 3D CNN output shape {tuple(raw_delta_volume.shape)}")
        raw_delta = raw_delta_volume.squeeze(1)

        denom = torch.sum(phi.square(), dim=1, keepdim=True) + self.eps
        delta_measurement = self.measure(raw_delta, phi).unsqueeze(1)
        null_delta = raw_delta - phi * delta_measurement / denom
        output = x_base + null_delta
        output_measurement = self.measure(output, phi)
        if enforce_invariant:
            tolerance = self.consistency_tolerance(measurement)
            baseline_error = float(
                (baseline_measurement - measurement).detach().abs().max().item()
            )
            output_error = float(
                (output_measurement - measurement).detach().abs().max().item()
            )
            if baseline_error > tolerance:
                raise RuntimeError(
                    f"strong baseline violates measurement: {baseline_error} > {tolerance}"
                )
            if output_error > tolerance:
                raise RuntimeError(
                    f"temporal null-space output violates measurement: "
                    f"{output_error} > {tolerance}"
                )
        return {
            "output": output,
            "x0": x_base,
            "raw_delta": raw_delta,
            "null_delta": null_delta,
            "x0_measurement": baseline_measurement,
            "output_measurement": output_measurement,
            "input_volume": input_volume,
            "raw_delta_volume": raw_delta_volume,
        }

    @staticmethod
    def expand_phi(phi: Tensor, batch_size: int) -> Tensor:
        if phi.ndim == 3:
            phi = phi.unsqueeze(0).expand(batch_size, -1, -1, -1)
        if phi.ndim != 4 or phi.shape[1] != CR:
            raise ValueError(f"phi must have shape [B,{CR},H,W] or [{CR},H,W]")
        return phi

    @staticmethod
    def measure(x: Tensor, phi: Tensor) -> Tensor:
        return torch.sum(phi * x, dim=1)

    def consistency_tolerance(self, measurement: Tensor) -> float:
        return 2e-6 * max(1.0, float(measurement.detach().abs().max().item()))

    def forward(self, measurement: Tensor, phi: Tensor) -> Tensor:
        return self.forward_components(measurement, phi)["output"]
