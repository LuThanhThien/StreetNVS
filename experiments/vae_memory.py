"""Limit convolution workspace while preserving every spatial and temporal input."""

import torch
import torch.nn.functional as F
from diffsynth.models.wan_video_vae import CausalConv3d, unpatchify


def bounded_conv(layer, x, cache_x=None, *, rows=16, min_width=100):
    if x.shape[-1] < min_width:
        return CausalConv3d.forward(layer, x, cache_x)
    left, right, top, bottom, past, future = layer._padding
    st, sy, sx = layer.stride
    dt, dy, dx = layer.dilation
    kt, ky, kx = (k - 1 for k in layer.kernel_size)
    nt = (x.shape[2] + past + future - dt * kt - 1) // st + 1
    ny = (x.shape[3] + top + bottom - dy * ky - 1) // sy + 1
    nx = (x.shape[4] + left + right - dx * kx - 1) // sx + 1
    history = cache_x if past else None
    if history is not None:
        past -= history.shape[2]
    out = x.new_empty((x.shape[0], layer.out_channels, nt, ny, nx))
    for y in range(0, ny, rows):
        end = min(y + rows, ny)
        first_input = y * sy - top
        last_input = (end - 1) * sy + ky * dy + 1 - top
        band = slice(max(first_input, 0), min(last_input, x.shape[3]))
        stripe = x[:, :, :, band, :]
        if history is not None:
            stripe = torch.cat((history[:, :, :, band, :].to(x), stripe), dim=2)
        stripe = F.pad(
            stripe,
            (
                left,
                right,
                max(-first_input, 0),
                max(last_input - x.shape[3], 0),
                past,
                future,
            ),
        ).contiguous()
        out[:, :, :, y:end] = F.conv3d(
            stripe,
            layer.weight,
            layer.bias,
            layer.stride,
            0,
            layer.dilation,
            layer.groups,
        )
    return out


def bound_workspace(model, rows, min_width=100):
    from functools import partial

    for module in model.modules():
        if isinstance(module, CausalConv3d):
            module.forward = partial(bounded_conv, module, rows=rows, min_width=min_width)


class HostCache(list):
    """Keep temporal features across decoder calls; transfer only the accessed layer."""

    def __setitem__(self, key, value):
        super().__setitem__(
            key, value.cpu() if isinstance(value, torch.Tensor) else value
        )

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return value.cuda() if isinstance(value, torch.Tensor) else value


def decode_frames(pipe, z):
    """Use the released Wan2.2 VAE's causal schedule; export each chunk immediately."""
    vae = pipe.vae
    model = vae.model
    z = z.cuda()
    mean, inv_std = [s.to(z).view(1, model.z_dim, 1, 1, 1) for s in vae.scale]
    x = model.conv2(z / inv_std + mean)
    model.clear_cache()
    cache = HostCache(model._feat_map)
    decoded = 0
    for i in range(x.shape[2]):
        chunk = model.decoder(
            x[:, :, i : i + 1], feat_cache=cache, feat_idx=[0], first_chunk=i == 0
        )
        pixels = unpatchify(chunk, patch_size=2).clamp_(-1, 1)
        if not torch.isfinite(pixels).all():
            raise ValueError(f"Non-finite output in decoder chunk {i}")
        images = pipe.vae_output_to_video(pixels)
        yield from images
        decoded += len(images)
        if i in (0, 5, 10, 15, x.shape[2] - 1):
            print(f"Decoded {decoded} frames", flush=True)
