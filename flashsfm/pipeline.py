# Modified in this fork to enable e-means and bidirectional voting by default.
import torch, numpy as np, math
from types import SimpleNamespace as NS
from . import frontend as F, backend as B
from .frontend import Timer
from .lib import call

DEV = "cuda"
CFG = dict(
    K=8192,  # features per photo
    KM=2048,  # of these the coarsest are matched
    KW=4096,  # features used when matching around weak links
    small=((1000, 8192, 4096), (500, 16384, 8192)),  # sets with at most so many pairs of photos: all pairs are matched, with at least K, KM features
    emeans_bidir=True,  # e-means Top16 tiles, then the smaller directional vote count
    nbr=24,
    always=10,
    world=4.0,
    minv=6,
    thr=2.0,
    hyps=2,
    min_inl=20,
    gp_q=100,
    gp_iters=0,
    scales=(32.0, 8.0, 2.0),
    peak=0.004,
    bapt=2,
    tolf=1e-3,
    itf=8,
    it0=8,
    tol0=1e-2,
    tol1=3e-3,
    lam=1e-7,
    fixr=2,  # rounds of the coarse bundle adjustment that keep the averaged rotations
    ks=(-0.12, -0.09, -0.06, -0.03, 0, 0.03),  # radial distortions tried together with the focal length (opt_k)
    shift=0.05,  # the geometry is repeated if the coarse bundle adjustment changes the focal length by more than this share, at most `again` times
    again=2,
    ratio=True,  # baseline lengths from features shared by several pairs
    loose=0.005,  # below this cohesion of the graph of verified pairs, the scene is treated as hardly connected (0: never)
    grow=12,  # rounds of matching around weak links
    strong=15,
    gcap=2.0,
    fair=4.0,  # random pairs per photo between parts that contradict each other
    gp_len=64,
    lud=True,
    ba_scale=2.0,
    opt_k=False,
    aspect=True,
    opt_pp=False,
    focal=None,
    verbose=0,
    sync=True,
)


def estimate_focal(kp, pp, pairs, m, nm, base, thr=1.0, n=(128, 256), top=512, few=50):
    """1-D search: the focal length for which 5-point RANSAC explains most matches, over many pairs in one launch"""
    order = torch.argsort(nm, descending=True)
    top = min(top, len(pairs), max(8, int((nm >= few).sum())))  # a handful of matches agrees with any focal length
    one = torch.ones(kp.shape[0], device=DEV)

    def ev(fs, n):  # every (focal, pair) hypothesis is one thread block of a single launch
        q = order[torch.linspace(0, top - 1, min(n, top), device=DEV).long()]
        g = F.two_view(
            kp, one, pp, pairs, m, nm, thr, 1, q.int().repeat(len(fs)), 1.0, False, fs.float().repeat_interleave(len(q)).contiguous()
        )[4].view(len(fs), len(q))
        return (g / nm[q].clamp(min=1)).sum(1)

    fs = base * torch.logspace(math.log10(0.35), math.log10(2.8), 28, device=DEV)
    i = int(ev(fs, n[0]).argmax())
    lo, hi = fs[max(0, i - 1)], fs[min(len(fs) - 1, i + 1)]
    f2 = torch.exp(torch.linspace(math.log(float(lo)), math.log(float(hi)), 9, device=DEV))
    return float(f2[int(ev(f2, n[1]).argmax())])


def undistort(kp, pp, kn, h):
    """kn: radial term for coordinates divided by h (half the longer side), so that it does not depend on the focal length"""
    d = kp[..., :2] - pp[:, None]
    q = (d * d).sum(-1, keepdim=True) / h**2
    return torch.cat([pp[:, None] + d / (1 + kn * q), kp[..., 2:]], -1).contiguous()


def estimate_lens(kp, pp, pairs, m, nm, base, thr, ks, n=(64, 128)):
    """2-D search over focal length and radial distortion, scored like estimate_focal"""
    sel = torch.argsort(nm, descending=True)[:512]
    one = torch.ones(kp.shape[0], device=DEV)

    def ev(k, fs, n):
        q = sel[torch.linspace(0, len(sel) - 1, min(n, len(sel)), device=DEV).long()]
        g = F.two_view(
            undistort(kp, pp, k, base / 2), one, pp, pairs, m, nm, thr, 1, q.int().repeat(len(fs)), 1.0, False,
            fs.float().repeat_interleave(len(q)).contiguous(),
        )[4].view(len(fs), len(q))
        return (g / nm[q].clamp(min=1)).sum(1)

    fs = base * torch.logspace(math.log10(0.35), math.log10(2.8), 28, device=DEV)
    s = torch.stack([ev(k, fs, n[0]) for k in ks])
    a, i = divmod(int(s.argmax()), len(fs))
    f2 = torch.exp(torch.linspace(math.log(float(fs[max(0, i - 1)])), math.log(float(fs[min(len(fs) - 1, i + 1)])), 9, device=DEV))
    dk = ks[1] - ks[0]
    k2 = [ks[a] - dk / 2, ks[a], ks[a] + dk / 2]
    s = torch.stack([ev(k, f2, n[1]) for k in k2])
    a, i = divmod(int(s.argmax()), len(f2))
    return float(f2[i]), k2[a]


def cohesion(N, pairs, ok, squarings=10):
    """second smallest eigenvalue of the normalised Laplacian of the graph of verified pairs (0: the scene falls apart). Power iteration by repeated squaring."""
    A = torch.zeros(N, N, device=DEV)
    i, j = pairs[ok, 0].long(), pairs[ok, 1].long()
    A[i, j] = A[j, i] = 1
    d = A.sum(1).clamp(min=1e-9)
    A = A / (d[:, None] * d).sqrt()
    v = (d / d.sum()).sqrt()  # the eigenvector of eigenvalue 0
    M = (A + torch.eye(N, device=DEV)) / 2 - v[:, None] * v
    x = torch.randn(N, 4, device=DEV, generator=torch.Generator(DEV).manual_seed(0))
    for _ in range(squarings):
        M = M @ M
        M = M / M.diagonal().max().clamp(min=1e-30)
    x = M @ x
    x = x - v[:, None] * (v @ x)
    return float((1 - (x * (A @ x)).sum(0) / (x * x).sum(0).clamp(min=1e-30)).min())


def weak_link_candidates(N, pairs, ok, tried, strong, cap):
    """Untried pairs around weak links. A verified pair whose photos have few verified neighbours in common is a thin bridge between two parts of the scene;
    the neighbours of its two photos probably see the same place (query expansion [Agarwal 2009], transitive matching in COLMAP)"""
    A = torch.zeros(N, N, device=DEV)
    i, j = pairs[ok, 0].long(), pairs[ok, 1].long()
    A[i, j] = A[j, i] = 1
    A2, d = A @ A, A.sum(1)
    w = A2[i, j] + (A2 @ A)[i, j] - (d[i] + d[j] - 1) < strong  # paths of two and three links besides the link itself
    if not w.any():
        return None
    W = torch.zeros(N, N, device=DEV)
    W[i[w], j[w]] = W[j[w], i[w]] = 1
    B1 = A @ W  # one step from an end of a weak link
    S = B1 + B1.t() + 0.1 * (B1 @ A)
    S = torch.triu(S + S.t(), 1)
    S[tried] = 0
    S[A > 0] = 0
    k = min(cap, int((S > 0).sum()))
    if k == 0:
        return None
    v = S.view(-1).topk(k)[1]
    return torch.stack([v // N, v % N], 1).int().contiguous()


def coherent_conflicts(N, pairs, R, ok, err, thr=10.0, loop=3.0, least=2):
    """Verified pairs that contradict the averaged rotations although they agree with each other in triangles: signs of two versions of the scene, e.g. a building
    whose sides look alike. Single wrong pairs do not close triangles."""
    c = ok & (err > thr) & (err < 999)
    if int(c.sum()) < least:
        return None
    G = torch.zeros(N, N, 3, 3, device=DEV)
    i, j = pairs[ok, 0].long(), pairs[ok, 1].long()
    G[i, j], G[j, i] = R[ok], R[ok].mT
    has = torch.zeros(N, N, dtype=torch.bool, device=DEV)
    has[i, j] = has[j, i] = True
    e = c.nonzero()[:, 0]
    n = []
    for q in e.split(512):
        a, b = pairs[q, 0].long(), pairs[q, 1].long()
        P = torch.einsum("nkab,nkcb->nkac", G[a], R[q][:, None].expand(-1, N, -1, -1))  # (a -> k) (a -> b)^T = b -> k
        t = ((P * G[b]).sum((2, 3)) - 1) / 2
        n.append((has[a] & has[b] & (t > math.cos(math.radians(loop)))).sum(1))
    c[e] = torch.cat(n) >= least
    return c if int(c.sum()) else None


def unbiased_pairs(N, pairs, ok, err, seed, tried, n, thr=5.0):
    """Random untried pairs between the parts of the scene that the contradicting links (seed) join. The pairs chosen so far were chosen because the photos look alike,
    which favours look-alike sides of a building; a random sample lets both versions compete on equal terms."""
    A, X = torch.eye(N, device=DEV), torch.zeros(N, N, device=DEV)
    f = ok & (err < thr)
    A[pairs[f, 0].long(), pairs[f, 1].long()] = A[pairs[f, 1].long(), pairs[f, 0].long()] = 1
    X[pairs[seed, 0].long(), pairs[seed, 1].long()] = X[pairs[seed, 1].long(), pairs[seed, 0].long()] = 1
    A = ((A @ A) > 0).float()
    S = torch.triu((A @ X @ A) > 0, 1) & ~tried & ~tried.t() & (A == 0)
    v = S.view(-1).nonzero()[:, 0]
    if len(v) == 0:
        return None
    v = v[torch.randperm(len(v), device=DEV, generator=torch.Generator(DEV).manual_seed(0))[:n]]
    return torch.stack([v // N, v % N], 1).int().contiguous()


def run(images, **kw):
    C = NS(**{**CFG, **kw})
    T = Timer(C.sync)
    T.start()
    N = len(images.names)
    log = {}
    every = False
    for most, K, KM in C.small:  # the smaller the set, the more features it can afford
        if N * (N - 1) // 2 <= most:
            every, C.K, C.KM, C.KW = True, max(C.K, K), max(C.KM, KM), max(C.KW, KM)
    size = torch.from_numpy(images.size).to(DEV)
    pp = (
        (size / 2.0).float().contiguous()
        if getattr(images, "pp", None) is None
        else torch.as_tensor(images.pp, device=DEV).float().contiguous()
    )
    wh = images.size.max(1)
    _, ci = np.unique(images.size, axis=0, return_inverse=True)
    G = ci.max() + 1
    ci = torch.from_numpy(ci.reshape(-1).astype(np.int32)).to(DEV)
    if G > 4:
        ci = torch.zeros_like(ci)
        G = 1  # near-identical sizes (undistorted sets): one physical camera
    kp, desc, cnt = F.extract(images, C.K, peak=C.peak)
    T.lap("sift")
    if every:
        pairs = torch.triu_indices(N, N, 1, device=DEV).t().int().contiguous()
    else:
        V = F.vote(desc, cnt, emeans_bidir=C.emeans_bidir)
        pairs = F.select_pairs(V, C.nbr, C.minv, C.always)
    T.lap("vote")
    m, nm = F.match(desc, cnt, pairs, C.KM)
    T.lap("match")
    k0, kpu, h = 0.0, kp, float(wh.max()) / 2
    if C.opt_k and C.ks and not C.focal:
        f0, kn = estimate_lens(kp, pp, pairs, m, nm, 2 * h, C.thr, C.ks)
        k0, kpu = kn * (f0 / h) ** 2, undistort(kp, pp, kn, h)
    else:
        f0 = C.focal or estimate_focal(kp, pp, pairs, m, nm, 2 * h)
    T.lap("focal")
    def geometry(f0, k0, kpu, again, first=True):
        """matches -> poses and points"""
        nonlocal pairs, m, nm, pp
        log.setdefault("start", []).append((round(f0, 1), round(k0, 4)))
        log["f0"] = log["start"][-1]
        foc = torch.full((N,), f0, device=DEV)
        Rr, tr_, ni, ang, sc, inl = F.two_view(kpu, foc, pp, pairs, m, nm, C.thr, C.hyps)
        T.lap("twoview")
        good = lambda ni, nm: (ni >= C.min_inl) & (ni > 0.25 * nm)

        RA = B.rotation_averaging_gpu if N > 400 else B.rotation_averaging
        first_ra = None
        log["cohesion"] = cohesion(N, pairs, good(ni, nm)) if C.loose else 1.0
        loose = log["cohesion"] < C.loose

        def add(new, KM):
            """match, verify, append; returns the share of pairs that pass"""
            nonlocal pairs, m, nm, Rr, tr_, ni, ang, sc, inl
            a = F.match(desc, cnt, new, KM)
            b = F.two_view(kpu, foc, pp, new, *a, C.thr, C.hyps)
            k = good(b[2], a[1])
            log.setdefault("grow", []).append((len(new), int(k.sum())))
            tried[new[:, 0].long(), new[:, 1].long()] = True
            if k.any():
                cat = lambda x, y: torch.cat([x, y[k]]).contiguous()
                pairs, m, nm = cat(pairs, new), cat(m, a[0]), cat(nm, a[1])
                Rr, tr_, ni, ang, sc, inl = (cat(x, y) for x, y in zip((Rr, tr_, ni, ang, sc, inl), b))
            return float(k.float().mean())

        if loose:
            tried = torch.zeros(N, N, dtype=torch.bool, device=DEV)
            tried[pairs[:, 0].long(), pairs[:, 1].long()] = True
            for it in range(C.grow if first else 0):
                new = weak_link_candidates(N, pairs, good(ni, nm), tried, C.strong, int(C.gcap * N))
                if new is None:
                    break
                if it == 0 and len(new) > N // 2:  # a sample tells whether links are weak because matches were missed, or because there is nothing more to see
                    q = torch.randperm(len(new), device=DEV, generator=torch.Generator(DEV).manual_seed(0))
                    if add(new[q[: N // 2]].contiguous(), C.KW) < 0.1:
                        break
                    new = new[q[N // 2 :]].contiguous()
                if add(new, C.KW) < 0.03:
                    break
            T.lap("grow")
            ok = good(ni, nm)
            wr = torch.where(ok, ni.clamp(max=1000) / 1000.0, 0.0).float()
            first_ra = RA(N, pairs.cpu().numpy(), Rr.cpu().numpy(), wr.cpu().numpy())
            err = torch.as_tensor(first_ra[2], device=DEV)
            seed = coherent_conflicts(N, pairs, Rr, ok, err)
            log["conflicts"] = 0 if seed is None else int(seed.sum())
            if log["conflicts"] >= max(10, 0.1 * N):
                new = unbiased_pairs(N, pairs, ok, err, seed, tried, int(C.fair * N))
                if new is not None and add(new, C.KM) > 0:
                    first_ra = None
            T.lap("sample")
        p_ = pairs.cpu().numpy()
        n_ = ni.cpu().numpy()
        r_ = (ni / nm.clamp(min=1)).cpu().numpy()
        ok = (n_ >= C.min_inl) & (r_ > 0.25)
        w = np.where(ok, np.minimum(n_, 300) / 300.0, 0).astype(np.float32)
        Rn = Rr.cpu().numpy()
        wr = np.where(ok, np.minimum(n_, 1000) / 1000.0, 0).astype(np.float32)
        R, reg, err, nreg = first_ra or RA(N, p_, Rn, wr)
        w[err > 5] = 0
        wr[err > 5] = 0
        R, reg, err, nreg = RA(N, p_, Rn, wr)
        use = (w > 0) & (err < 5)
        T.lap("rotavg")
        R = torch.from_numpy(R).to(DEV)
        intr = torch.tensor([[f0, k0]] * G, device=DEV)
        tr = B.build_tracks(kp, pairs, m, nm, inl, torch.from_numpy(use.astype(np.uint8)).to(DEV))
        T.lap("tracks")
        t3 = B.subset(tr, tr.len >= 3)
        sub = B.subset(t3, B.pick_subset(t3, N, C.gp_q))
        v = B.bearings(sub, R, intr, ci, pp)
        gl = []
        rg = torch.from_numpy(reg).to(DEV)

        def norm(c, *xs):
            mu = c[rg].median(0)[0]
            s = (c[rg] - mu).norm(dim=1).median()
            return [(a - mu) / s for a in (c, *xs)]

        if C.lud:
            wt = torch.from_numpy(w * use).to(DEV) * (ang / 0.05).clamp(0.02, 1.0)
            c0 = B.lud_positions(N, pairs, R, tr_, wt, rg)
            starts = []
            if C.ratio:
                starts = [norm(c0)[0].contiguous()] if loose else []
                u = c0[pairs[:, 0].long()] - c0[pairs[:, 1].long()]
                x0 = u.norm(dim=1).clamp(min=1e-6).log()
                x, nb = B.baseline_ratios(kpu, foc, pp, pairs, m, inl, Rr, tr_, wt, x0)
                c0 = B.scaled_positions(N, pairs, R, tr_, wt * torch.where(nb >= 10, 1.0, 1e-3), rg, x.exp())
            (c0,) = norm(c0)
            log["c_lud"] = c0
            T.lap("lud")
            c = c0.contiguous()
            X = torch.zeros(sub.nt, 3, device=DEV)
            if C.gp_iters:
                c, X = B.global_positioning(
                    sub, N, v, C.gp_iters, c0=c, X0=B.triangulate(sub, R, c, intr, ci, pp, 32.0, 1), log=gl
                )
        else:
            c, X = B.global_positioning(sub, N, v, C.gp_iters, log=gl)
        log["gp"] = gl
        T.lap("gp")
        c, X = norm(c, X)
        log["c_gp"] = c.clone()
        log["R_gp"] = R.clone()
        bl = []
        fixk = not C.opt_k
        asp = C.aspect and fixk
        call("fs_ba_mode", int(asp))  # pixel aspect ratio (undistorted sets often have fx != fy) takes the slot of k
        # coarse BA on the positioning subset, then BA on everything that survives filtering
        X = B.triangulate(sub, R, c, intr, ci, pp, C.scales[0])
        for i, sc_ in enumerate(C.scales):
            if i == 0 and C.lud and starts:  # hardly connected scene: try the layout without baseline ratios as well, keep the one that fits better
                L = []
                for z in (c, starts[0]):
                    L.append(B.bundle_adjust(sub, R, z, intr, ci, pp, B.triangulate(sub, R, z, intr, ci, pp, sc_), C.it0, sc_, fixk, False, tol=C.tol0, log=bl, fix_R=C.fixr > 0))
                log["two"] = (bl[-2][1], bl[-1][1])
                R, c, intr, X = L[1] if bl[-1][1] < 0.9 * bl[-2][1] else L[0]
                continue
            R, c, intr, X = B.bundle_adjust(
                sub, R, c, intr, ci, pp, X, C.it0, sc_, fixk, False, tol=C.tol0, log=bl, fix_R=i < C.fixr
            )
        T.lap("ba0")
        f1, k1 = float(intr[ci.long(), 0].median()), float(intr[ci.long(), 1].median()) if C.opt_k else 0.0
        if again and not C.focal and 0.3 < f1 / f0 < 3 and abs(f1 / f0 - 1) > C.shift:
            # the camera model at the start was wrong, and with it the relative rotations: repeat the geometry with the better one
            call("fs_ba_mode", 0)
            return geometry(f1, k1, undistort(kp, pp, k1 * (h / f1) ** 2, h) if C.opt_k else kp, again - 1, False)
        X = B.triangulate(t3, R, c, intr, ci, pp, 4.0)
        k, ln, ca, e = B.stats(t3, R, c, intr, ci, pp, X, 8.0)
        full, X = t3.filter(k, ca < math.cos(math.radians(1.0)), 3, X)
        X = X.contiguous()
        R, c, intr, X = B.bundle_adjust(full, R, c, intr, ci, pp, X, 8, C.ba_scale, fixk and not asp, tol=C.tol1, lam=C.lam, log=bl)
        T.lap("ba1")
        if C.opt_pp:
            call("fs_ba_mode", int(asp) + 2)
            intr = torch.cat([intr, torch.zeros(G, 2, device=DEV)], 1)
            R, c, intr, X = B.bundle_adjust(
                full, R, c, intr, ci, pp, X, 8, C.ba_scale, fixk and not asp, tol=C.tol1, lam=C.lam, log=bl
            )
        k, ln, ca, e = B.stats(full, R, c, intr, ci, pp, X, 4.0)
        full, X = full.filter(k, ca < math.cos(math.radians(1.0)), 3, X)
        X = X.contiguous()
        R, c, intr, X = B.bundle_adjust(full, R, c, intr, ci, pp, X, C.itf, 1.0, fixk and not asp, tol=C.tolf, lam=C.lam, log=bl)
        T.lap("ba2")
        log["ba"] = bl
        nobs = torch.bincount(full.img.long(), minlength=N)
        reg = reg & (nobs.cpu().numpy() >= 15)
        call("fs_ba_mode", 0)
        if C.opt_pp:
            pp = (pp + intr[ci.long(), 2:]).contiguous()
            intr = intr[:, :2].contiguous()
        fxy = intr[:, :1].repeat(1, 2)
        if asp:
            fxy[:, 1] *= 1 + intr[:, 1]
            intr = intr * intr.new_tensor([1.0, 0.0])
        log.update(
            pairs=len(p_),
            used=int(use.sum()),
            tracks=tr.nt,
            t3=t3.nt,
            sub=(sub.nt, sub.no),
            full=(full.nt, full.no),
            nreg=int(reg.sum()),
        )
        c = c * C.world
        X = X * C.world  # 3DGS trainers have absolute-scale thresholds tuned for COLMAP-like extents
        return NS(
            R=R,
            c=c,
            intr=intr,
            fxy=fxy,
            ci=ci,
            pp=pp,
            X=X,
            tracks=full,
            reg=reg,
            names=images.names,
            T=T.t,
            log=log,
            size=images.size,
        )

    return geometry(f0, k0, kpu, C.again)
