# Modified in this fork for e-means tile selection and bidirectional voting.
"""Images -> features -> verified pairs. Everything stays on the GPU."""

import torch, ctypes, time
from .lib import call

DEV = "cuda"


class Timer:
    def __init__(s, on=True):
        s.on = on
        s.t = {}
        s.last = None

    def start(s):
        if s.on:
            torch.cuda.synchronize()
        s.last = time.perf_counter()

    def lap(s, k):
        if s.on:
            torch.cuda.synchronize()
        n = time.perf_counter()
        s.t[k] = s.t.get(k, 0) + n - s.last
        s.last = n


_sift = {}


def sift_ctx(B, W, H, K):
    k = (B, W, H, K)
    if k not in _sift:
        for v in _sift.values():
            call("fs_sift_destroy", v)
        _sift.clear()
        _sift[k] = ctypes.c_void_p(call("fs_sift_create", B, W, H, K, ret=ctypes.c_void_p))
    return _sift[k]


def extract(images, K=4096, B=16, peak=0.02 / 3, edge=10.0, ori=2):
    N, H, W = len(images.names), images.H, images.W
    h = sift_ctx(B, W, H, K)
    kp = torch.zeros(N, K, 4, device=DEV)
    de = torch.zeros(N, K, 128, dtype=torch.uint8, device=DEV)
    cn = torch.zeros(N, dtype=torch.int32, device=DEV)
    sz = torch.from_numpy(images.size).to(DEV, non_blocking=True)
    keep = []
    for i in range(0, N, B):
        g = images.gray(i, min(N, i + B))
        keep.append(g)
        call("fs_sift_run", h, g, sz[i:], g.shape[0], i, kp, de, cn, peak, edge, ori)
        if len(keep) > 4:
            keep.pop(0)
    cn.clamp_(max=K)
    # coarse-to-fine order: the first k rows of an image are its k coarsest (most repeatable) features
    o = torch.argsort(kp[..., 2], dim=1, descending=True)
    kp = torch.gather(kp, 1, o[..., None].expand(-1, -1, 4)).contiguous()
    de = torch.gather(de, 1, o[..., None].expand(-1, -1, 128)).contiguous()
    return kp, de.half().mul_(1 / 512.0), cn


def _candidate_tiles(d, cnt, tile=8, top=16, nearby=2):
    """Keep nearby tiles and the union of both directions' top distant tiles."""
    from torch.nn.functional import normalize, pad

    n, k, dim = d.shape
    b = (n + tile - 1) // tile
    if b <= top + nearby + 1:
        return torch.ones(b, b, device=d.device, dtype=torch.bool).triu()
    valid = torch.arange(k, device=d.device) < cnt[:, None]
    train = normalize(d[::8][valid[::8]].float(), dim=1)
    words = 4096
    if len(train) < words:
        return torch.ones(b, b, device=d.device, dtype=torch.bool).triu()

    from faiss.contrib.e_means.e_means_torch import Emeans

    em = Emeans(d=dim, k=words, nepochs=3., spherical=True, seed=42,
                assignment_backend="native", capture_assignments=False)
    em._automatic = False  # Torch 2.7 lacks the BF16 addmm out_dtype option.
    em.train(train)
    vocab = normalize(em.centroids.float(), dim=1).half().T.contiguous()
    labels = torch.cat([(x @ vocab).max(1).indices for x in d.reshape(-1, dim).split(16384)])
    hist = torch.zeros((n, words), device=d.device)
    hist.scatter_add_(1, labels.view(n, k), valid.float())
    idf = ((n + 1) / (1 + (hist > 0).sum(0))).log()
    h = normalize(hist.sqrt() * idf, dim=1)
    a = b * tile - n
    scores = pad(h @ h.T, (0, a, 0, a), value=-1).view(b, tile, b, tile).amax((1, 3))
    i = torch.arange(b, device=d.device)
    keep = (i[:, None] - i).abs() <= nearby
    scores.masked_fill_(keep, -torch.inf)
    keep.scatter_(1, scores.topk(top, dim=1).indices, True)
    return (keep | keep.T).triu()


def vote(desc, cnt, k=512, tile=8, ratio=0.8, maxd=0.7, emeans_bidir=False):
    """Preemptive matching, optionally with e-means pruning and two-way voting."""
    N = desc.shape[0]
    d = desc[:, :k]
    c = cnt.clamp(max=k)
    V = torch.zeros(N, N, dtype=torch.int32, device=DEV)
    if emeans_bidir:
        if (k, tile, ratio, maxd) != (512, 8, 0.8, 0.7):
            raise ValueError("Bidirectional voting uses 512 features, 8-image tiles and the default thresholds")
        assert d.shape == (N, 512, 128) and d.dtype == torch.half and c.dtype == torch.int32
        assert torch.cuda.current_stream() == torch.cuda.default_stream()
        tiles = (_candidate_tiles(d, c).nonzero() * tile).tolist()
        reverse = torch.zeros_like(V)
    else:
        tiles = ((a, b) for a in range(0, N, tile) for b in range(a, N, tile))
    S = torch.empty(tile * k, tile * k, dtype=torch.half, device=DEV)
    full = d.reshape(N * k, 128)
    for a, b in tiles:
        A = full[a * k : (a + tile) * k]
        Bm = full[b * k : (b + tile) * k]
        na, nb = A.shape[0], Bm.shape[0]
        out = S.view(-1)[: na * nb].view(na, nb)
        torch.mm(A, Bm.t(), out=out)
        if emeans_bidir:
            call("fs_vote_both", out, na // k, nb // k, a, b, N, c, V, reverse)
        else:
            call("fs_vote", out, k, nb, na // k, nb // k, a, b, N, c, V, ratio, maxd)
    if emeans_bidir:
        V = torch.minimum(V, reverse)
    return V + V.t()


def select_pairs(V, k=24, minv=6, always=10):
    N = V.shape[0]
    v, j = V.topk(min(k, N - 1), dim=1)
    M = torch.zeros(N, N, dtype=torch.bool, device=DEV)
    ok = v >= minv
    ok[:, :always] |= v[:, :always] > 0
    M.scatter_(1, j, ok)
    return torch.triu(M | M.t(), 1).nonzero().int().contiguous()


def match(desc, cnt, pairs, K=4096, M=1024, tile=None, ratio=0.8, maxd=0.7):
    P = pairs.shape[0]
    tile = tile or max(1, (4096 * 4096) // (K * K))
    d = desc[:, :K]
    c = cnt.clamp(max=K)
    S = torch.empty(tile, K, K, dtype=torch.half, device=DEV)
    best = torch.empty(tile * K, dtype=torch.int32, device=DEV)
    col = torch.empty_like(best)
    m = torch.zeros(P, M, 2, dtype=torch.int32, device=DEV)
    nm = torch.zeros(P, dtype=torch.int32, device=DEV)
    pl = pairs.long()
    dt = d.transpose(1, 2)
    for p in range(0, P, tile):
        q = pl[p : p + tile]
        n = q.shape[0]
        if tile == 1:
            torch.mm(d[q[0, 0]], dt[q[0, 1]], out=S[0])
        else:
            torch.bmm(d[q[:, 0]], dt[q[:, 1]], out=S[:n])
        call("fs_match", S, K, n, p, pairs, c, best, col, m, nm, M, ratio, maxd)
    return m, nm


def two_view(kp, foc, pp, pairs, m, nm, thr=2.0, hyps=2, sel=None, fscale=1.0, want_inl=True, fsv=None):
    P = pairs.shape[0] if sel is None else sel.shape[0]
    K, M = kp.shape[1], m.shape[1]
    R = torch.empty(P, 3, 3, device=DEV)
    t = torch.empty(P, 3, device=DEV)
    n = torch.empty(P, dtype=torch.int32, device=DEV)
    a = torch.empty(P, device=DEV)
    s = torch.empty(P, device=DEV)
    inl = torch.empty(P, M, dtype=torch.uint8, device=DEV) if want_inl else None
    call(
        "fs_twoview", kp, foc, pp, pairs, m, nm, P, K, M, float(thr), hyps, R, t, n, a, s, inl, sel, float(fscale), fsv
    )
    return R, t, n, a, s, inl
