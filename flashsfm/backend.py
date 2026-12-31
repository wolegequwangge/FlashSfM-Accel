# Modified in this fork to reuse accepted BA linearizations and solve for free parameters.
"""Verified pairs -> rotations -> tracks -> global positioning -> bundle adjustment."""

import torch, numpy as np, ctypes
from .lib import call, _L

DEV = "cuda"


def np_ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _log(R):
    """rotation matrices -> rotation vectors"""
    v = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s, c = v.norm(dim=1) / 2, (R.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2
    t = torch.atan2(s, c)
    w = v * torch.where(s < 1e-9, 0.5, t / (2 * s).clamp(min=1e-12))[:, None]
    q = (s < 1e-6) & (c < 0)  # half a turn: the axis is in the symmetric part
    if q.any():
        S = R[q] + torch.eye(3, device=R.device, dtype=R.dtype)
        k = S.diagonal(dim1=1, dim2=2).argmax(1)
        w[q] = np.pi * torch.nn.functional.normalize(S[torch.arange(len(k), device=R.device), k], dim=1)
    return w


def rotation_averaging_gpu(N, pairs, Rrel, w, sigma=5.0, l1=8, gm=20):
    """the same steps as fs_rotavg; faster from a few hundred photos"""
    R0, reg, _, n = rotation_averaging(N, pairs, Rrel, w, sigma, 0, 0)  # maximum spanning tree
    f64 = torch.float64
    use = np.flatnonzero((w > 0) & reg[pairs[:, 0]])
    e = torch.as_tensor(use, device=DEV)
    pt = torch.as_tensor(pairs, device=DEV).long()[e]
    i, j = pt[:, 0], pt[:, 1]
    Q = torch.as_tensor(Rrel, device=DEV)[e].to(f64)
    b = torch.as_tensor(w, device=DEV)[e].to(f64)
    R = torch.as_tensor(R0, device=DEV).to(f64)
    out = torch.as_tensor(~reg, device=DEV).to(f64)
    sg = np.deg2rad(sigma)
    res = lambda R: _log(R[j].mT @ Q @ R[i])
    r = res(R)
    it = 0
    while it < l1 + gm:
        q = (r * r).sum(1)
        u = b * (1 / torch.sqrt(q + 1e-6) if it < l1 else 100 * sg**4 / (q + sg * sg) ** 2)
        A = torch.zeros(N * N, device=DEV, dtype=f64)
        A.index_add_(0, torch.cat([i * N + j, j * N + i]), torch.cat([-u, -u]))
        d = torch.zeros(N, device=DEV, dtype=f64).index_add_(0, i, u).index_add_(0, j, u)
        A = A.view(N, N)
        A.diagonal().add_(d + 1e-9 * d.mean() + out)
        k = int(reg.argmax())
        A[k, k] *= 2
        g = torch.zeros(N, 3, device=DEV, dtype=f64).index_add_(0, j, u[:, None] * r).index_add_(0, i, -u[:, None] * r)
        L, info = torch.linalg.cholesky_ex(A)
        x = torch.cholesky_solve(g, L)
        if int(info):
            break
        K = torch.zeros(N, 3, 3, device=DEV, dtype=f64)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -x[:, 2], x[:, 1], -x[:, 0]
        K = K - K.mT
        t = x.norm(dim=1).clamp(min=1e-12)[:, None, None]
        R = R @ (torch.eye(3, device=DEV, dtype=f64) + torch.sin(t) / t * K + (1 - torch.cos(t)) / t**2 * (K @ K))
        r = res(R)
        it += 1
        if float(x.abs().sum()) / max(1, n) < 2e-5:
            if it > l1:
                break
            it = l1
    err = np.full(len(pairs), 1e3, np.float32)
    err[use] = torch.rad2deg(r.norm(dim=1)).float().cpu().numpy()
    return R.float().cpu().numpy(), reg, err, n


def rotation_averaging(N, pairs, Rrel, w, sigma=5.0, l1=8, gm=20):
    P = len(pairs)
    pairs, Rrel, w = (np.ascontiguousarray(a) for a in (pairs, Rrel, w))
    R = np.empty((N, 3, 3), np.float32)
    reg = np.empty(N, np.uint8)
    err = np.empty(P, np.float32)
    n = _L.fs_rotavg(
        N, P, np_ptr(pairs), np_ptr(Rrel), np_ptr(w), np_ptr(R), np_ptr(reg), np_ptr(err), ctypes.c_float(sigma), l1, gm
    )
    return R, reg.astype(bool), err, n


class Tracks:
    """CSR tracks sorted by decreasing length (thread = track, so neighbouring lanes do equal work)"""

    def __init__(s, img, xy, ln, node=None):
        s.img, s.xy, s.len, s.node = img, xy, ln, node
        s.ptr = torch.zeros(ln.shape[0] + 1, dtype=torch.int32, device=DEV)
        s.ptr[1:] = ln.cumsum(0)

    nt = property(lambda s: s.len.shape[0])
    no = property(lambda s: s.img.shape[0])

    def tid(s):
        return torch.repeat_interleave(torch.arange(s.nt, device=DEV), s.len.long(), output_size=s.no)

    def filter(s, keep_obs, keep_track=None, minlen=2, X=None):
        tid = s.tid()
        k = keep_obs.bool()
        if keep_track is not None:
            k = k & keep_track[tid]
        ln = torch.zeros(s.nt, dtype=torch.int32, device=DEV).index_add_(0, tid, k.int())
        good = ln >= minlen
        k = k & good[tid]
        o = torch.argsort(ln, descending=True, stable=True)
        ng = int(good.sum())
        o = o[:ng]
        rank = torch.empty(s.nt, dtype=torch.long, device=DEV)
        rank[o] = torch.arange(ng, device=DEV)
        i = k.nonzero()[:, 0]
        i = i[torch.argsort(rank[tid[i]], stable=True)]
        t = Tracks(s.img[i], s.xy[i], ln[o], s.node[i] if s.node is not None else None)
        return (t, X[o]) if X is not None else t


def build_tracks(kp, pairs, m, nm, inl, use, minlen=2, maxlen=64):
    N, K = kp.shape[:2]
    P, M = m.shape[:2]
    L = torch.empty(N * K, dtype=torch.int32, device=DEV)
    call("fs_tracks", L, N * K, pairs, m, inl, nm, use, K, M, P)
    Ll = L.long()
    c = torch.bincount(Ll, minlength=N * K)
    node = (c[Ll] >= minlen).nonzero()[:, 0]
    lab = Ll[node]
    o = torch.argsort(lab, stable=True)
    node, lab = node[o], lab[o]
    img = node // K  # images ascending inside a track
    dup = torch.zeros_like(lab, dtype=torch.bool)
    same = (lab[1:] == lab[:-1]) & (img[1:] == img[:-1])
    dup[1:] |= same
    dup[:-1] |= same
    node, lab, img = node[~dup], lab[~dup], img[~dup]
    _, inv, ln = torch.unique_consecutive(lab, return_inverse=True, return_counts=True)
    start = torch.cumsum(ln, 0) - ln
    keep = (torch.arange(len(lab), device=DEV) - start[inv]) < maxlen
    return Tracks(img.int(), kp.view(-1, 4)[node, :2], ln.int(), node).filter(keep, None, minlen)


def pick_subset(tr, N, q):
    """evidence-guided track selection: keep a track if it is among the q longest of any image"""
    tid = tr.tid()
    im = tr.img.long()
    o = torch.argsort(im, stable=True)
    c = torch.bincount(im, minlength=N)
    st = torch.cumsum(c, 0) - c  # tracks already sorted by length
    rk = torch.arange(tr.no, device=DEV) - st[im[o]]
    k = torch.zeros(tr.nt, dtype=torch.bool, device=DEV)
    k[tid[o[rk < q]]] = True
    return k


def subset(tr, k):
    ko = k[tr.tid()]
    return Tracks(tr.img[ko], tr.xy[ko], tr.len[k], None if tr.node is None else tr.node[ko])


def n_dense(tr, cut, cap):
    """how many (longest) tracks go through the dense Z Z^T path; the rest scatter len^2 blocks atomically"""
    return min(int((tr.len > cut).sum()), cap)


def solve(S, rhs, diag, lam, eps=1e-8, free=None, check=False):
    # Keep the full diagonal mean (including ones for constrained variables).
    s = torch.rsqrt(diag + eps * diag.mean() + 1e-20)
    if free is not None:
        # Only the lower triangle is valid. Keep the free indices in order.
        S = S[free[:, None], free]
        rhs, s = rhs[free], s[free]
    A = S * s[:, None] * s[None]
    A.diagonal().add_(lam + 1e-6)
    L, info = torch.linalg.cholesky_ex(A)
    if check and int(info) != 0:
        return None, info
    dx = torch.cholesky_solve((rhs * s)[:, None], L)[:, 0] * s
    if free is not None:
        dx = torch.zeros_like(diag).index_copy_(0, free, dx)
    return dx, info


def bearings(tr, R, intr, ci, pp):
    im = tr.img.long()
    f = intr[ci.long()[im]]
    p = (tr.xy - pp[im]) / f[:, :1]
    q = (p * p).sum(1, keepdim=True)
    p = p / (1 + f[:, 1:2] * q)
    b = torch.nn.functional.normalize(torch.cat([p, torch.ones_like(p[:, :1])], 1), dim=1)
    return torch.einsum("nji,nj->ni", R[im], b)


def lud_positions(N, pairs, R, t, w, reg, iters=16, delta=1e-2):
    """convex camera positioning: min sum w |c_i - c_j - s v|, s >= 1, v = R_j^T t. IRLS, one 3N Cholesky per step"""
    i, j = pairs[:, 0].long(), pairs[:, 1].long()
    v = torch.einsum("nba,nb->na", R[j], t)
    I = torch.eye(3, device=DEV)
    vv = v[:, :, None] * v[:, None]
    n = 3 * N
    k3 = torch.arange(3, device=DEV)
    r = k3[None, :, None]
    q = k3[None, None]
    ix = lambda a, b: ((a * 3)[:, None, None] + r) * n + (b * 3)[:, None, None] + q
    lo, hi = torch.minimum(i, j), torch.maximum(i, j)
    idx = torch.cat([ix(i, i), ix(j, j), ix(hi, lo)]).reshape(-1)
    c = None
    u = None
    sc = torch.ones_like(w)
    for it in range(iters):
        if u is None:
            a = w
            free = torch.zeros_like(w)
            tgt = v
        else:
            sc = (u * v).sum(1)
            free = (sc > 1).float()
            e = u - sc.clamp(min=1)[:, None] * v
            a = w / torch.sqrt((e * e).sum(1) + delta**2 * med**2)
            tgt = v * (1 - free)[:, None]
        H = a[:, None, None] * (I - 0.999 * free[:, None, None] * vv)
        b = a[:, None] * tgt
        A = torch.zeros(n * n, device=DEV).index_add_(0, idx, torch.cat([H, H, -H]).reshape(-1)).view(n, n)
        g = torch.zeros(N, 3, device=DEV).index_add_(0, i, b).index_add_(0, j, -b)
        # .999: a whisper of the along-ray term keeps the scale gauge pinned to the current estimate
        if u is not None:
            h = (a * free * 0.001 * sc)[:, None] * v
            g.index_add_(0, i, h).index_add_(0, j, -h)
        d = A.diagonal()
        A.diagonal().add_(1e-6 * d.mean() + (~reg).float().repeat_interleave(3))
        L, _ = torch.linalg.cholesky_ex(A)
        c = torch.cholesky_solve(g.reshape(-1, 1), L).view(N, 3)
        u = c[i] - c[j]
        med = (u.norm(dim=1) * (w > 0)).sum() / (w > 0).sum()
    return c


def _gram(G, N, nn, block=200000):
    """G G^T of a sparse matrix, through dense blocks of columns"""
    (r, c), v = G.indices(), G.values()
    o = torch.argsort(c)
    r, c, v = r[o], c[o], v[o]
    Q = torch.zeros(N, N, device=DEV)
    for a in range(0, nn, block):
        s, e = torch.searchsorted(c, torch.tensor([a, a + block], device=DEV)).tolist()
        D = torch.zeros(N, min(block, nn - a), device=DEV)
        D[r[s:e], c[s:e] - a] = v[s:e]
        Q += D @ D.t()
    return Q


def baseline_ratios(kp, foc, pp, pairs, m, inl, R, t, w, x0, per=64, irls=2, cg=10, sig=0.05, w3=0.1, anchor=1e-6):
    """log length of every pair's baseline. A feature matched in two pairs has one depth in its photo, so the depths triangulated from each pair (unit baseline)
    tell the ratio of the two baselines: min sum w |x_e + log z_en - D_n| over baselines x and feature depths D. Robust linear problem, D eliminated, conjugate gradients.
    -> x, number of usable matches per pair"""
    N, K = kp.shape[:2]
    P, M = m.shape[:2]
    ok = inl.bool() & (w > 0)[:, None]
    ok &= ok.cumsum(1) <= per
    e, q = ok.nonzero(as_tuple=True)
    a = m[e, q].long()
    i, j = pairs[e, 0].long(), pairs[e, 1].long()

    def ray(c, f):
        d = (kp[c, f, :2] - pp[c]) / foc[c][:, None]
        return torch.nn.functional.normalize(torch.cat([d, torch.ones_like(d[:, :1])], 1), dim=1)

    di, dj, v = torch.einsum("nab,nb->na", R[e], ray(i, a[:, 0])), ray(j, a[:, 1]), t[e]
    g, vi, vj = (di * dj).sum(1), (v * di).sum(1), (v * dj).sum(1)
    s2 = (torch.linalg.cross(di, dj) ** 2).sum(1).clamp(min=1e-9)
    zj, zi = (vj - g * vi) / s2, (g * vj - vi) / s2
    k = (zj > 0) & (zi > 0) & (s2 > 0.01**2)
    e, s2, a, i, j = e[k], s2[k], a[k], i[k], j[k]
    E = torch.cat([e, e])
    n = torch.cat([i * K + a[:, 0], j * K + a[:, 1]])
    l = torch.cat([zi[k], zj[k]]).log()
    b = (s2 / w3**2).clamp(max=1).repeat(2)
    _, n = torch.unique(n, return_inverse=True)
    nn = int(n.max()) + 1
    add = lambda size, idx, val: torch.zeros(size, device=DEV).index_add_(0, idx, val)
    x = x0.clone()
    r = None
    for it in range(irls):
        if it == 0:
            h = b
        else:
            h = b / torch.sqrt(r * r + sig**2)
        d = add(nn, n, h).clamp(min=1e-12)
        he = add(P, E, h)
        mu = anchor * (he + he.mean()) + 1e-6  # weak pull towards x0: the common scale, and pairs that share no feature with others, are not determined otherwise
        prec = he + mu
        A = lambda y: prec * y - add(P, E, h * (add(nn, n, h * y[E]) / d)[n])
        res = add(P, E, h * ((add(nn, n, h * (x[E] + l)) / d)[n] - l)) - he * x - mu * (x - x0)
        if it < 2:  # second level: one unknown scale per photo, solved directly; it carries scale across long chains of photos
            pi, pj = pairs[:, 0].long(), pairs[:, 1].long()
            q = h / d[n].sqrt() / 2
            G = torch.sparse_coo_tensor(torch.stack([torch.cat([pi[E], pj[E]]), torch.cat([n, n])]), torch.cat([q, q]), (N, nn)).coalesce()
            Q = (G @ G.t()).to_dense() if N > 700 else _gram(G, N, nn)
            S = torch.zeros(N * N, device=DEV).index_add_(0, torch.cat([pi * N + pi, pj * N + pj, pi * N + pj, pj * N + pi]), (prec / 4).repeat(4)).view(N, N) - Q
            S.diagonal().add_(1e-5 * S.diagonal().mean() + 1e-9)
            Li, bad = torch.linalg.cholesky_ex(S)
            Li = None if int(bad) else torch.cholesky_inverse(Li)

        def M(y):
            z = y / prec
            if Li is not None:
                u = Li @ (add(N, pi, y) + add(N, pj, y)) / 4
                z = z + u[pi] + u[pj]
            return z

        z = M(res)
        p_ = z
        rz = (res * z).sum()
        stop = 1e-8 * rz + 1e-12
        for _ in range(cg):
            Ap = A(p_)
            al = torch.where(rz > stop, rz / (p_ * Ap).sum().clamp(min=1e-20), 0.0)  # converged: stand still
            x = x + al * p_
            res = res - al * Ap
            z = M(res)
            rn = (res * z).sum()
            p_ = z + torch.where(rz > stop, rn / rz.clamp(min=1e-20), 0.0) * p_
            rz = rn
        D = add(nn, n, h * (x[E] + l)) / d
        r = x[E] + l - D[n]
    return torch.where(x.isfinite(), x, x0).clamp(x0 - 5, x0 + 5), torch.bincount(e, minlength=P)


def scaled_positions(N, pairs, R, t, w, reg, b, iters=10, delta=0.1):
    """camera positions from directions and lengths of the baselines: min sum w |c_i - c_j - b v| / b, robust, linear"""
    i, j = pairs[:, 0].long(), pairs[:, 1].long()
    v = torch.einsum("nba,nb->na", R[j], t) * b[:, None]
    n = N
    a = w / b**2
    for it in range(iters):
        A = torch.zeros(n * n, device=DEV).index_add_(0, torch.cat([i * n + i, j * n + j, i * n + j, j * n + i]), torch.cat([a, a, -a, -a])).view(n, n)
        g = torch.zeros(N, 3, device=DEV).index_add_(0, i, a[:, None] * v).index_add_(0, j, -a[:, None] * v)
        A.diagonal().add_(1e-6 * A.diagonal().mean() + (~reg).float())
        c = torch.cholesky_solve(g, torch.linalg.cholesky_ex(A)[0])
        e = (c[i] - c[j] - v).norm(dim=1) / b
        a = w / b**2 / torch.sqrt(e * e + delta**2)
    return c


def global_positioning(tr, N, v, iters=60, hub=0.1, seed=0, c0=None, X0=None, tol=1e-3, log=None):
    g = torch.Generator(DEV).manual_seed(seed)
    c = (torch.rand(N, 3, device=DEV, generator=g) * 2 - 1) if c0 is None else c0.clone()
    X = torch.rand(tr.nt, 3, device=DEV, generator=g) * 2 - 1
    d = torch.ones(tr.no, device=DEV)
    if X0 is not None:
        X = X0
        u = X[tr.tid()] - c[tr.img.long()]
        d = ((u * v).sum(1) / (u * u).sum(1).clamp(min=1e-12)).clamp(1e-5, 1e3)
    n3 = 3 * N
    B = [
        [
            torch.empty(n3, n3, device=DEV),
            torch.empty(n3, device=DEV),
            torch.empty(n3, device=DEV),
            torch.empty(tr.nt, 9, device=DEV),
        ]
        for _ in range(2)
    ]
    cost = torch.zeros(1, dtype=torch.float64, device=DEV)
    nd = n_dense(tr, 6, 6144)
    Z = torch.empty(n3, 3 * nd, device=DEV)
    lam, best, cur = 1e-4, None, 0
    st = (c, X, d)
    hist = []
    for it in range(iters + 1):
        S, rhs, diag, Vi = B[1 - cur]
        call("fs_gp_build", tr.ptr, tr.img, v, st[0], st[1], st[2], tr.nt, n3, lam, hub, S, rhs, diag, Vi, cost, Z, nd)
        if nd:
            S.addmm_(Z, Z.t(), alpha=-1)
        e = cost.item()
        if best is None or e < best:
            done = best is not None and (best - e) < tol * best
            hist.append(e)
            best, acc, cur, blam = e, st, 1 - cur, lam
            lam = max(lam / 3, 1e-7)
            if done and len(hist) > 8 and hist[-4] - e < 3 * tol * hist[-4]:
                break
        else:
            lam = min(lam * 8, 1e3)
        if it == iters:
            break
        S, rhs, diag, Vi = B[cur]
        if blam != lam and acc is not st:
            pass
        dc, info = solve(S, rhs, diag, lam)
        dc = dc.contiguous()
        X2 = torch.empty_like(X)
        d2 = torch.empty_like(d)
        call("fs_gp_update", tr.ptr, tr.img, v, acc[0], dc, acc[1], acc[2], tr.nt, blam, hub, Vi, X2, d2)
        st = (acc[0] + dc.view(N, 3), X2, d2)
    if log is not None:
        log.append((it, best / tr.no))
    return acc[0], acc[1]


def bundle_adjust(
    tr, R, c, intr, ci, pp, X, iters=10, scale=2.0, fix_k=True, fix_f=False, tol=1e-3, lam=1e-4, log=None, prior=None, fix_R=False
):
    """fix_R: keep the rotations. prior: (mean [G,2], weight [G,2]) on (log f, k), for photo collections where every image has its own weakly constrained camera"""
    N, G = R.shape[0], intr.shape[0]
    I = intr.shape[1]
    n = 6 * N + I * G
    nt = tr.nt
    # Only accepted states need a linearization. On rejection reuse this one.
    S = torch.empty(n, n, device=DEV)
    rhs = torch.empty(n, device=DEV)
    diag = torch.empty(n, device=DEV)
    W = torch.empty(tr.no, 18 + 3 * I, device=DEV)
    Vi = torch.empty(nt, 9, device=DEV)
    cost = torch.zeros(1, dtype=torch.float64, device=DEV)
    st = (R, c, intr, X)
    best, h = None, []
    free = None
    if fix_R or fix_k or fix_f:
        fixed = torch.zeros(n, dtype=torch.bool, device=DEV)
        if fix_R:
            fixed[:6 * N].view(N, 6)[:, :3] = True
        if fix_f:
            fixed[6 * N::I] = True
        if fix_k:
            fixed[6 * N + 1::I] = True
        free = (~fixed).nonzero().flatten()
    for it in range(iters + 1):
        args = (tr.ptr, tr.img, tr.xy, st[0], st[1], st[2], ci, pp, st[3], nt)
        call("fs_ba_cost", *args, float(scale), cost)
        e = cost.item()
        if prior is not None:
            dv = torch.stack([st[2][:, 0].log() - prior[0][:, 0], st[2][:, 1] - prior[0][:, 1]], 1)
            z = slice(6 * N, n)
            e += float((prior[1] * dv * dv).sum())
        if best is None or e < best:
            done = best is not None and best - e < tol * best
            h.append(e)
            best, acc = e, st
            if done or it == iters:
                break
            # nd=0 accumulates observed blocks directly for every track. Keep
            # the original point damping before decreasing the camera damping.
            call("fs_ba_build", *args, N, n, lam, float(scale), S, rhs, diag, W, Vi, cost, None, 0)
            if prior is not None:
                S.diagonal()[z] += prior[1].reshape(-1)
                diag[z] += prior[1].reshape(-1)
                rhs[z] -= (prior[1] * dv).reshape(-1)
            if free is not None:
                diag.masked_fill_(fixed, 1)
            lam = max(lam / 5, 1e-8)
        else:
            if it == iters:
                break
            lam = min(lam * 10, 1e3)
        # A partial factor is unusable. Carry the actual damping into the next LM decision.
        while True:
            dx, info = solve(S, rhs, diag, lam, free=free, check=True)
            if dx is not None:
                break
            if lam >= 1e3:
                raise torch.linalg.LinAlgError(f"BA Cholesky failed at pivot {int(info)}")
            lam = min(max(10 * lam, 1e-6), 1e3)
        dx = dx.contiguous()
        s2 = [torch.empty_like(a) for a in acc]
        call("fs_ba_update", tr.ptr, tr.img, ci, nt, N, G, dx, W, Vi, *acc, *s2)
        st = tuple(s2)
    if log is not None:
        log.append((it, (best / max(1, tr.no)) ** 0.5, [round(x / max(1, tr.no), 3) for x in h]))
    return acc


def triangulate(tr, R, c, intr, ci, pp, scale=2.0, iters=6, X=None):
    init = X is None
    X = torch.zeros(tr.nt, 3, device=DEV) if init else X.clone()
    call("fs_triangulate", tr.ptr, tr.img, tr.xy, R, c, intr, ci, pp, tr.nt, float(scale), iters, int(init), X)
    return X


def stats(tr, R, c, intr, ci, pp, X, thr):
    k = torch.empty(tr.no, dtype=torch.uint8, device=DEV)
    ln = torch.empty(tr.nt, dtype=torch.int32, device=DEV)
    a = torch.empty(tr.nt, device=DEV)
    e = torch.empty(tr.nt, device=DEV)
    call("fs_stats", tr.ptr, tr.img, tr.xy, R, c, intr, ci, pp, X, tr.nt, float(thr), k, ln, a, e)
    return k, ln, a, e
