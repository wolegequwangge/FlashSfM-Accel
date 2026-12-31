"""Run with PYTHONPATH=. python verify/ba.py after building FlashSfM."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from flashsfm import backend as B


def check_reduced_solve():
    x = torch.randn(20, 20, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
    S = x @ x.T + torch.eye(20)
    rhs, diag = x[0].clone(), S.diagonal().clone()
    fixed = torch.tensor([0, 1, 2, 6, 7, 8, 12, 13, 14, 19])
    free = torch.arange(20)[~torch.isin(torch.arange(20), fixed)]
    diag[fixed] = 1
    reduced, info = B.solve(S.tril(), rhs, diag, 1e-4, free=free, check=True)
    assert int(info) == 0
    S[fixed, :], S[:, fixed], rhs[fixed] = 0, 0, 0
    S[fixed, fixed] = 1
    full, _ = B.solve(S, rhs, diag, 1e-4)
    torch.testing.assert_close(reduced, full, rtol=1e-11, atol=1e-12)


def check_rejection():
    # Force a failed factorization, a rejected update and a terminal acceptance.
    costs, steps, builds = iter([10, 12, 9]), [], []
    tr = SimpleNamespace(nt=1, no=1, ptr=None, img=None, xy=None)

    def call(name, *args):
        if name == "fs_ba_cost":
            args[-1].fill_(next(costs))
        elif name == "fs_ba_build":
            builds.append(args[12])
            S, rhs, diag = args[14:17]
            S.zero_().diagonal().fill_(1)
            S[3, 3] = -2e-4
            rhs.fill_(1)
            diag.fill_(1)
        else:
            assert name == "fs_ba_update"
            dx = args[6]
            assert (dx[:3] == 0).all() and dx[7] == 0
            steps.append(float(dx[3]))
            for src, dst in zip(args[9:13], args[13:17]):
                dst.copy_(src)

    x = torch.ones(1)
    with patch.object(B, "DEV", "cpu"), patch.object(B, "call", call):
        B.bundle_adjust(tr, x, x, x.view(1, 1).expand(1, 2), None, None, x, iters=2, lam=5e-5, fix_R=True)
    assert builds == [5e-5]
    # First successful damping is 1e-3. Rejection must increase it to 1e-2.
    expected = 1 / (torch.tensor([1e-3, 1e-2]) + 1e-6 - 2e-4)
    torch.testing.assert_close(torch.tensor(steps), expected)


if __name__ == "__main__":
    check_reduced_solve()
    check_rejection()
    print("BA checks passed")
