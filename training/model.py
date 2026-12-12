"""Train only reconstruction layers. Match the fixed five-image app interface."""
from __future__ import annotations
import torch
from torch.nn import functional as F

from archs.realviformer_arch import RealViformer


def model_for(weights, device, refine=False):
    model = RealViformer(num_feat=48, num_blocks=[2, 3, 4, 1], heads=[1, 2, 4],
        ffn_expansion_factor=2.66, merge_head=2, bias=False, LayerNorm_type='BiasFree',
        ch_compress=True, squeeze_factor=[4, 4, 4], masked=True)
    payload = torch.load(weights, map_location='cpu', weights_only=True)
    state = payload.get('params', payload)
    state.pop('attn_merge.attn.masktemp', None)  # unused tensor in author's checkpoint
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    for layer in (model.upconv1, model.upconv2, model.conv_hr, model.conv_last):
        layer.requires_grad_(True)
    if refine:
        model.refinement.requires_grad_(True)
    return model.to(device)


def y(image):
    return .2126 * image[:, :1] + .7152 * image[:, 1:2] + .0722 * image[:, 2:3]


def blur(x, sigma):
    radius = int(3 * sigma + .5)
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel = torch.softmax(-.5 * (t / sigma).square(), 0)
    padded = F.pad(x, (radius, radius, radius, radius), mode='replicate')
    return F.conv2d(F.conv2d(padded, kernel.view(1, 1, 1, -1)), kernel.view(1, 1, -1, 1))


def composite(original, prediction, strength):
    """Differentiable approximation of the 4x Hybrid luminance path.

    Strong detail and implausibly large changes get less AI influence. The
    native renderer additionally guards isolated interpolation overshoots.
    """
    src = y(original)
    delta = y(prediction.clamp(0, 1)) - src
    def smooth(a, b, value):
        t = ((value - a) / (b - a)).clamp(0, 1)
        return t.square() * (3 - 2 * t)
    local = (src - blur(src, 2.8)).abs() * 255
    trust = (1 - .55 * smooth(12, 40, local)) * (1 - .7 * smooth(18, 60, delta.abs() * 255))
    base = src + strength * (strength + (1-strength) * trust) * delta
    detail = base - blur(base, 2.8)
    gain = .4 + .6 * smooth(1., 5., blur(local, 2.8))
    return (base + .3 * gain * detail).clamp(0, 1)


def edge_excursion(restored, reference):
    """Measure luma outside the local reference envelope around strong edges.

    All masks come from the target. Softening a structure cannot hide it
    from this penalty. A small area floor bounds the gradient on sparse clips.
    """
    with torch.no_grad():
        high = F.max_pool2d(reference, 5, stride=1, padding=2)
        low = -F.max_pool2d(-reference, 5, stride=1, padding=2)
        strong = (high - low >= 40 / 219).to(reference.dtype)
        band = F.max_pool2d(strong, 7, stride=1, padding=3)
    outside = (restored - high).relu() + (low - restored).relu()
    return (outside * band).sum() / band.sum().clamp_min(.05 * band.numel())


def losses(prediction, target, original, strength, edge_weight=0.):
    # Ignore artificial crop borders. Penalize error *changes*, not motion.
    composed = composite(original, prediction, strength)[:, :, 16:-16, 16:-16]
    reference = y(target)[:, :, 16:-16, 16:-16]
    diff = composed - reference
    raw = (prediction - target)[:, :, 16:-16, 16:-16]
    def penalty(x):
        return (x.square() + 1e-6).sqrt().mean()
    spatial = .5 * (penalty(diff.diff(dim=2)) + penalty(diff.diff(dim=3)))
    temporal = penalty(diff.diff(dim=0))
    hybrid = penalty(diff) + .3 * spatial + .25 * temporal
    excursion = edge_excursion(composed, reference) if edge_weight else diff.new_zeros(())
    objective = hybrid + edge_weight * excursion
    total = .3 * penalty(raw) + .7 * objective / strength
    return total, torch.stack([objective.detach(), diff.abs().mean().detach(),
                               temporal.detach(), spatial.detach(), raw.abs().mean().detach(),
                               excursion.detach(), hybrid.detach()])
