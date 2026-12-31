"""Check the combined CUDA votes against two independent one-way evaluations."""

from unittest.mock import patch

import torch
from flashsfm import frontend as F


def check(desc, cnt):
    # Reuse the exact sampled vocabulary and mask for both paths.
    make_mask = F._candidate_tiles
    masks = []

    def capture(*args):
        masks.append(make_mask(*args))
        return masks[-1]

    with patch.object(F, "_candidate_tiles", capture):
        actual = F.vote(desc, cnt, emeans_bidir=True)
    mask, = masks
    forward = F.vote(desc, cnt)
    backward = F.vote(desc.flip(0).contiguous(), cnt.flip(0).contiguous()).flip((0, 1))
    block = torch.arange(len(desc), device=desc.device) // 8
    keep = (mask | mask.T)[block[:, None], block]
    expected = torch.minimum(forward, backward) * keep
    assert torch.equal(actual, expected)
    assert torch.equal(F.select_pairs(actual), F.select_pairs(expected))
    print(len(desc), "images,", int(mask.sum()), "retained tiles,", int((forward != backward).sum() // 2), "asymmetric pairs")
    return mask, forward, backward


if __name__ == "__main__":
    torch.manual_seed(54)
    for n in (17, 163, 224, 235):
        x = torch.randn(n, 512, 128, device="cuda") * .055
        x[::2] += torch.randn(512, 128, device="cuda") * .12
        cnt = torch.randint(300, 550, (n,), device="cuda", dtype=torch.int32)
        if n == 163:
            cnt[::8] = 0
        d = torch.nn.functional.normalize(x.abs(), dim=2).half()
        d[torch.arange(512, device="cuda")[None, :] >= cnt[:, None]] = 0
        mask, f, r = check(d, cnt)
        assert (f != r).any()
        assert bool((mask | mask.T).all()) == (n <= 163)
