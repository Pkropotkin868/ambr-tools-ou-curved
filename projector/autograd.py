from array_api_compat import device, torch
from torch.autograd import Function # pyright: ignore[reportMissingImports]
from .projector import Projector

# Glue functions between torch autograd functionality and ambr.Projector operators.
# Implementations are likely not very optimal but should work with any projector class.
# More details: https://pytorch.org/docs/stable/notes/extending.html

class Proj(Function):
    @staticmethod
    def forward(ctx, volume: torch.Tensor, projector: Projector) -> torch.Tensor:
        sinogram = torch.zeros(projector.projection_size, dtype=torch.float32, device=device(volume))
        projector.proj(volume.detach(), sinogram)
        ctx.projector = projector
        return sinogram

    @staticmethod
    def backward(ctx, grad_input: torch.Tensor) -> tuple[torch.Tensor, None]:
        projector = ctx.projector
        volume = torch.zeros(projector.volume_size, dtype=torch.float32, device=device(grad_input))
        projector.back(volume, grad_input)
        return volume, None

class Back(Function):
    @staticmethod
    def forward(ctx, sinogram: torch.Tensor, projector: Projector) -> torch.Tensor:
        volume = torch.zeros(projector.volume_size, dtype=torch.float32, device=device(sinogram))
        projector.back(volume, sinogram.detach())
        ctx.projector = projector
        return volume

    @staticmethod
    def backward(ctx, grad_input: torch.Tensor) -> tuple[torch.Tensor, None]:
        projector = ctx.projector
        sinogram = torch.zeros(projector.projection_size, dtype=torch.float32, device=device(grad_input))
        projector.back(grad_input, sinogram)
        return sinogram, None

__all__ = ['Proj', 'Back']
