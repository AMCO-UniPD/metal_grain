"""Validation of the ASTM E112 lineal-intercept module. Run: `python tests/test_e112.py` (or pytest).
Covers: G conversion, end rule, pooled estimator, lattice with analytic answer, Poisson-Voronoi against EXACT vector geometry
(segment-segment intersections on the Voronoi edges), CI/compliance logic."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from gbr_unet import measure as e112
U = e112


def test_g_conversion():
    assert abs(e112.g_number(56.5) - 5.0) < 0.02           # E112: G=5 <-> l = 0.0565 mm
    assert abs(e112.g_number(10.0) - 10.0) < 0.01          # l = 0.010 mm <-> G = 10
    assert abs((e112.g_number(25.0) - e112.g_number(50.0)) - 2.0) < 1e-3   # halving l adds exactly 2 G units


def test_end_rule():
    b = np.zeros((1, 20), bool); r = np.zeros(20, int); c = np.arange(20)
    b[0, 0] = True                                            # boundary exactly at line start -> 0.5
    assert e112.line_intercepts(b, r, c) == 0.5
    b[0, 9] = True; b[0, 19] = True                           # one interior + end -> 0.5 + 1 + 0.5
    assert e112.line_intercepts(b, r, c) == 2.0
    b[:] = False; b[0, 5:8] = True                            # a thick run counts once
    assert e112.line_intercepts(b, r, c) == 1.0


def test_pooled_not_mean_of_means():
    f1 = e112.FieldResult(100.0, 10.0, 1, 10.0); f2 = e112.FieldResult(100.0, 1.0, 1, 100.0)
    res = e112.summarize([f1, f2], px_per_um=1.0)
    assert abs(res.l_bar_px - 200 / 11) < 1e-9                # sum L / sum n, not (10+100)/2


def test_lattice_exact():
    N, d = 600, 40; b = np.zeros((N, N), bool); b[:, d // 2::d] = True      # vertical boundaries every d px
    rng = np.random.default_rng(0); lines = U.sample_lines((N, N), 800, rng, min_len=200)
    L = U.pooled_intercept(*U.line_counts(U.prep_binary(b), lines))
    # lines at angle th cross vertical lines every d/|cos th|; for isotropic lines mean intercept = pi*d/2 ... use analytic E[1/|cos|]-free check:
    # pooled length / pooled crossings for isotropic lines on parallel lattice = (pi/2) * d
    assert abs(L / (math.pi / 2 * d) - 1) < 0.04, L


def _voronoi_bias(n_seed, N=768, PAD=200, n_lines=500, seed=0):
    from scipy.spatial import Voronoi
    from skimage.draw import line as dline
    rng = np.random.default_rng(seed); ns = int(n_seed * ((N + 2 * PAD) / N) ** 2)
    s = rng.uniform(-PAD, N + PAD, (ns, 2)); vor = Voronoi(s); E = []
    for rv in vor.ridge_vertices:
        if -1 in rv: continue
        p, q = vor.vertices[rv[0]], vor.vertices[rv[1]]
        if max(p.max(), q.max()) < -5 or min(p.min(), q.min()) > N + 5: continue
        E.append((p, q))
    E = np.array(E); ras = np.zeros((N, N), bool)
    for p, q in E:
        r, c = dline(int(round(p[0])), int(round(p[1])), int(round(q[0])), int(round(q[1]))); ok = (r >= 0) & (r < N) & (c >= 0) & (c < N); ras[r[ok], c[ok]] = True
    lines = U.sample_lines((N, N), n_lines, rng, min_len=250); P, Q = E[:, 0], E[:, 1]; d2 = Q - P; ex = 0
    for r, c, _ in lines:
        a = np.array([r[0], c[0]], float); d1 = np.array([r[-1], c[-1]], float) - a; den = d1[0] * d2[:, 1] - d1[1] * d2[:, 0]; ap = P - a
        with np.errstate(all="ignore"):
            t = (ap[:, 0] * d2[:, 1] - ap[:, 1] * d2[:, 0]) / den; u = (ap[:, 0] * d1[1] - ap[:, 1] * d1[0]) / den
        ex += np.count_nonzero((den != 0) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1))
    tot = sum(L for *_, L in lines)
    return U.pooled_intercept(*U.line_counts(U.prep_binary(ras), lines)) / (tot / ex) - 1, tot / ex


def test_voronoi_against_exact_geometry():
    """Counting bias of the 3x3-dilation counter vs exact geometry: small for l >= ~45 px (benchmark images: about 45-175 px), grows below."""
    b1, l1 = _voronoi_bias(40); b2, l2 = _voronoi_bias(200)
    print(f"l={l1:.0f}px bias {b1:+.1%}; l={l2:.0f}px bias {b2:+.1%}")
    assert abs(b1) < 0.05 and abs(b2) < 0.06


def test_ci_and_compliance():
    fields = [e112.FieldResult(1000.0, 20.0, 5, 50.0), e112.FieldResult(1000.0, 25.0, 5, 40.0), e112.FieldResult(1000.0, 22.0, 5, 45.45)]
    res = e112.summarize(fields, px_per_um=1.0)
    assert res.compliant_count is True and res.n_fields == 3
    assert res.G_ci95 > 0 and res.ci95_rel > 0
    r = res.ci95_rel; assert abs(res.G_ci95 - (-U.G_SLOPE) * (-math.log10(1 - r))) < 1e-9   # wider (lower-l) side of the asymmetric G interval
    assert e112.summarize([e112.FieldResult(1000.0, 10.0, 5, 100.0)] * 2, px_per_um=1.0).compliant_count is False


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
