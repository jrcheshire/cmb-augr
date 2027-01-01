"""Tests for the JAX-native MASTER coupling matrices and estimator (augr.pseudo_cl_jax).

The main reference is NaMaster's ``NmtWorkspace``: deterministic, so these are
exact-agreement tests. Monte-Carlo recovery and gradient tests follow. pymaster is
imported per test, so the tests that do not need it still run where it is missing.
"""

import numpy as np
import pytest

healpy = pytest.importorskip("healpy")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from augr.pseudo_cl_jax import (  # noqa: E402
    MasterBBJax,
    bandpower_windows_bb,
    bin_matrices,
    coupling_matrices,
    decouple_operators,
    mask_power_spectrum,
    pseudo_cl_eb,
)

NSIDE, LMAX = 16, 24
SPIN2_ORDER = ["EE", "EB", "BE", "BB"]


def _smooth_mask(nside=NSIDE, b_cut_deg=20.0, width_deg=8.0):
    """Sigmoid |b| cut; smooth, so it needs no separate apodization."""
    npix = healpy.nside2npix(nside)
    lat = 90.0 - np.degrees(healpy.pix2ang(nside, np.arange(npix))[0])
    return 1.0 / (1.0 + np.exp(-(np.abs(lat) - b_cut_deg) / width_deg))


def _namaster_coupling(mask, nside=NSIDE, lmax=LMAX):
    """NaMaster's unbinned spin-2 coupling matrix, reshaped to [l1, i, l2, j]."""
    nmt = pytest.importorskip("pymaster")
    z = np.zeros(healpy.nside2npix(nside))
    fld = nmt.NmtField(mask, [z, z], spin=2, lmax=lmax)
    bpws = -np.ones(lmax + 1, dtype=int)
    bpws[2:] = (np.arange(2, lmax + 1) - 2) // 6
    bins = nmt.NmtBin(bpws=bpws, ells=np.arange(lmax + 1),
                      weights=np.ones(lmax + 1), lmax=lmax)
    wsp = nmt.NmtWorkspace.from_fields(fld, fld, bins)
    n = lmax + 1
    return np.asarray(wsp.get_coupling_matrix()).reshape(n, 4, n, 4)


def _augr_coupling(mask, nside=NSIDE, lmax=LMAX):
    w_ell = mask_power_spectrum(jnp.asarray(mask), nside=nside,
                                lmax_mask=3 * nside - 1)
    m_plus, m_minus = coupling_matrices(w_ell, lmax=lmax)
    return np.asarray(m_plus), np.asarray(m_minus)


def test_coupling_matrix_matches_namaster_elementwise():
    """All four spin-2 blocks, element by element, against NaMaster.

    Measured worst relative deviation 1.27e-15; gate 1e-11. EB<-BE and BE<-EB carry
    ``-M_minus``: M_plus and M_minus share one 3j table and differ only in the
    ``(-1)^(l1+l2+l3)`` selector, so the sign checks the parity split.
    """
    mask = _smooth_mask()
    m_plus, m_minus = _augr_coupling(mask)
    ref = _namaster_coupling(mask)
    expected = {(0, 0): m_plus, (1, 1): m_plus, (2, 2): m_plus, (3, 3): m_plus,
                (0, 3): m_minus, (3, 0): m_minus,
                (1, 2): -m_minus, (2, 1): -m_minus}
    for (i, j), want in expected.items():
        got = ref[:, i, :, j]
        np.testing.assert_allclose(
            want, got, rtol=1e-11, atol=1e-13,
            err_msg=f"{SPIN2_ORDER[i]}<-{SPIN2_ORDER[j]}")


def test_ee_bb_sector_is_closed():
    """{EE,BB} and {EB,BE} do not couple: the cross blocks are exactly zero.

    This makes the 2x2 {EE, BB} restriction in the decoupling exact.
    """
    ref = _namaster_coupling(_smooth_mask())
    coupled = {(0, 0), (1, 1), (2, 2), (3, 3), (0, 3), (3, 0), (1, 2), (2, 1)}
    for i in range(4):
        for j in range(4):
            if (i, j) in coupled:
                continue
            blk = ref[:, i, :, j]
            assert np.all(blk == 0.0), (
                f"{SPIN2_ORDER[i]}<-{SPIN2_ORDER[j]} not identically zero: "
                f"max|.| = {np.abs(blk).max():.3e}")


def test_coupling_is_null_below_ell_two():
    """Rows and columns below l=2 vanish, from |m1| <= l1 and |m2| <= l2.

    The columns rely on spin2_body's own |m2| <= L guard
    (test_wigner.test_spin2_body_zeroes_L_below_abs_m2).
    """
    m_plus, m_minus = _augr_coupling(_smooth_mask())
    for name, m in (("M+", m_plus), ("M-", m_minus)):
        assert np.all(m[:2, :] == 0.0), f"{name} rows l1<2 nonzero"
        assert np.all(m[:, :2] == 0.0), f"{name} cols l2<2 nonzero"


@pytest.mark.parametrize("n_iter,tol", [(0, 3e-4), (3, 1e-12)])
def test_mask_power_spectrum_matches_anafast(n_iter, tol):
    """W_l against healpy.anafast: equal at n_iter=3, visibly worse at n_iter=0.

    healpy.anafast defaults to iter=3, so n_iter=3 compares the same Jacobi scheme:
    measured 5.9e-16, gate 1e-12. On this mask n_iter = 0 / 1 / 2 gives 1.24e-3 / 5.3e-4 /
    1.3e-4; the n_iter=0 arm asserts a deviation above 3e-4.

    The comparison is a (2l+1)-weighted sum because an equator-symmetric mask has
    W_l ~ 1e-33 at odd l, where a per-l ratio is round-off noise.
    """
    mask = _smooth_mask()
    lmax_mask = 3 * NSIDE - 1
    mine = np.asarray(mask_power_spectrum(jnp.asarray(mask), nside=NSIDE,
                                          lmax_mask=lmax_mask, n_iter=n_iter))
    ref = healpy.anafast(mask, lmax=lmax_mask)
    ell = np.arange(lmax_mask + 1)
    wt = 2.0 * ell + 1.0
    rel = np.abs(wt * (mine - ref)).sum() / np.abs(wt * ref).sum()
    if n_iter == 3:
        assert rel < tol, f"n_iter=3 should bit-match anafast, got {rel:.2e}"
    else:
        assert rel > tol, (
            f"n_iter=0 should be visibly worse than anafast, got {rel:.2e} -- "
            "if this fails, n_iter has stopped mattering and the pinning in "
            "mask_power_spectrum needs re-deriving")


def test_coupling_matrices_jit_and_are_linear_in_w_ell():
    """coupling_matrices compiles under jit and is linear in W_l (rtol 1e-12).

    Linearity means the Wigner symbols are mask-independent constants.
    """
    w_ell = mask_power_spectrum(jnp.asarray(_smooth_mask()), nside=NSIDE,
                                lmax_mask=3 * NSIDE - 1)
    fn = jax.jit(lambda w: coupling_matrices(w, lmax=LMAX))
    mp1, mm1 = fn(w_ell)
    mp2, mm2 = fn(2.5 * w_ell)
    np.testing.assert_allclose(np.asarray(mp2), 2.5 * np.asarray(mp1),
                               rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(mm2), 2.5 * np.asarray(mm1),
                               rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# Binning, the 2x2 decoupling, and both bandpower windows
# ---------------------------------------------------------------------------


def _edges(lmax, delta_ell=8, low_hi=9):
    out = [(2, low_hi)] if low_hi >= 2 else []
    lo = low_hi + 1 if low_hi >= 2 else 2
    while lo <= lmax:
        out.append((lo, min(lo + delta_ell - 1, lmax)))
        lo += delta_ell
    return out


def _namaster_workspace(mask, edges, nside, lmax):
    nmt = pytest.importorskip("pymaster")
    z = np.zeros(healpy.nside2npix(nside))
    fld = nmt.NmtField(mask, [z, z], spin=2, lmax=lmax)
    bpws = -np.ones(lmax + 1, dtype=int)
    for i, (lo, hi) in enumerate(edges):
        bpws[lo:hi + 1] = i
    bins = nmt.NmtBin(bpws=bpws, ells=np.arange(lmax + 1),
                      weights=np.ones(lmax + 1), lmax=lmax)
    return nmt, nmt.NmtWorkspace.from_fields(fld, fld, bins)


def _ops_for(mask, edges, nside, lmax):
    w_ell = mask_power_spectrum(jnp.asarray(mask), nside=nside,
                                lmax_mask=3 * nside - 1)
    m_plus, m_minus = coupling_matrices(w_ell, lmax=lmax)
    b_w, b_s = bin_matrices(edges, lmax)
    return m_plus, m_minus, b_w, b_s, decouple_operators(m_plus, m_minus, b_w, b_s)


@pytest.mark.parametrize("nside,lmax", [(16, 24), (32, 48)])
def test_bandpower_windows_match_namaster(nside, lmax):
    """Both windows, element by element, against get_bandpower_windows().

    Measured: W_BB<-BB agrees to 1.9e-15 of peak, W_BB<-EE to 4.9e-17.
    """
    mask = _smooth_mask(nside)
    edges = _edges(lmax)
    _, _, _, _, ops = _ops_for(mask, edges, nside, lmax)
    w_bb, w_ee = (np.asarray(x) for x in bandpower_windows_bb(ops))
    _, wsp = _namaster_workspace(mask, edges, nside, lmax)
    ref = np.asarray(wsp.get_bandpower_windows())
    np.testing.assert_allclose(w_bb, ref[3, :, 3, :], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(w_ee, ref[3, :, 0, :], rtol=1e-10, atol=1e-13)


def test_naive_single_block_inverse_is_insufficient():
    """Ignoring that {EE, BB} is a 2x2 block gives a wrong bandpower window.

    ``solve(B_w M+ B_s^T, B_w M+)`` is off by 3.5% of the window peak (gate > 1e-3); the
    2x2 form matches NaMaster to 1e-10.
    """
    nside, lmax = 32, 48
    mask, edges = _smooth_mask(nside), _edges(lmax)
    m_plus, _, b_w, b_s, ops = _ops_for(mask, edges, nside, lmax)
    _, wsp = _namaster_workspace(mask, edges, nside, lmax)
    ref = np.asarray(wsp.get_bandpower_windows())[3, :, 3, :]

    correct = np.asarray(bandpower_windows_bb(ops)[0])
    naive = np.linalg.solve(np.asarray(b_w @ m_plus @ b_s.T),
                            np.asarray(b_w @ m_plus))
    peak = np.abs(ref).max()
    assert np.abs(correct - ref).max() / peak < 1e-10
    assert np.abs(naive - ref).max() / peak > 1e-3, (
        "the naive single-block inverse no longer deviates -- either the block "
        "structure changed or this tripwire has gone stale"
    )


def test_bpwf_rows_sum_to_unity_and_null_monopole():
    """W_BB<-BB rows sum to 1; W_BB<-EE rows sum to 0; l=0,1 columns vanish.

    The second says that a constant EE spectrum does not leak into BB once the mask coupling
    is deconvolved.
    """
    nside, lmax = 32, 48
    _, _, _, _, ops = _ops_for(_smooth_mask(nside), _edges(lmax), nside, lmax)
    w_bb, w_ee = (np.asarray(x) for x in bandpower_windows_bb(ops))
    np.testing.assert_allclose(w_bb.sum(axis=1), 1.0, rtol=1e-10)
    np.testing.assert_allclose(w_ee.sum(axis=1), 0.0, atol=1e-12)
    assert np.all(w_bb[:, :2] == 0.0) and np.all(w_ee[:, :2] == 0.0)


def test_decouple_matches_namaster_decouple_cell():
    """decouple_bb against wsp.decouple_cell(...)[3] on synthetic coupled spectra.

    The inputs are random because flat EE and BB would hide a swapped operator. Measured
    agreement 8.2e-16 relative; gate 1e-11.
    """
    nside, lmax = 32, 48
    mask, edges = _smooth_mask(nside), _edges(lmax)
    _, _, _, _, ops = _ops_for(mask, edges, nside, lmax)
    _, wsp = _namaster_workspace(mask, edges, nside, lmax)

    rng = np.random.default_rng(0)
    c_ee = np.abs(rng.normal(size=lmax + 1))
    c_bb = np.abs(rng.normal(size=lmax + 1))
    c_ee[:2] = 0.0
    c_bb[:2] = 0.0
    ref = np.asarray(wsp.decouple_cell(
        np.array([c_ee, np.zeros(lmax + 1), np.zeros(lmax + 1), c_bb])))[3]
    from augr.pseudo_cl_jax import decouple_bb
    mine = np.asarray(decouple_bb(ops, jnp.asarray(c_ee), jnp.asarray(c_bb)))
    np.testing.assert_allclose(mine, ref, rtol=1e-11, atol=1e-14)


def test_pseudo_cl_eb_matches_compute_coupled_cell():
    """The masked-map spin-2 analysis against nmt.compute_coupled_cell."""
    nmt = pytest.importorskip("pymaster")
    nside, lmax = 32, 48
    mask = _smooth_mask(nside)
    cl = np.concatenate([[0.0, 0.0], 1.0 / np.arange(2, lmax + 1) ** 2.0])
    b_alm = healpy.synalm(cl, lmax=lmax, new=True)
    zero = np.zeros_like(b_alm)
    q, u = healpy.alm2map_spin([zero, b_alm], nside, 2, lmax)

    c_ee, c_bb = pseudo_cl_eb(jnp.asarray(mask), jnp.asarray(np.stack([q, u])),
                              nside=nside, lmax=lmax)
    fld = nmt.NmtField(mask, [q, u], spin=2, lmax=lmax)
    ref = np.asarray(nmt.compute_coupled_cell(fld, fld))
    np.testing.assert_allclose(np.asarray(c_ee), ref[0], rtol=1e-10, atol=1e-20)
    np.testing.assert_allclose(np.asarray(c_bb), ref[3], rtol=1e-10, atol=1e-20)


def test_masterbb_jax_is_drop_in_for_masterbb():
    """MasterBBJax matches the NaMaster-backed MasterBB property for property.

    bin_centers is NaMaster's bin-weight mean (the bin midpoint for uniform weights), not
    the bandpower-window centroid, which differs by 0.13 here.
    """
    pytest.importorskip("pymaster")
    from augr.masking import galactic_mask
    from augr.pseudo_cl import MasterBB, apodize_mask

    nside, lmax = 32, 48
    mask = np.asarray(apodize_mask(np.asarray(galactic_mask(nside, 0.7)), 8.0))
    edges = _edges(lmax)
    ref = MasterBB.build(mask, bin_edges=edges, nside=nside, lmax=lmax)
    mine = MasterBBJax.build(jnp.asarray(mask), bin_edges=edges, nside=nside,
                             lmax=lmax)

    assert mine.bin_edges == ref.bin_edges
    assert mine.n_bins == ref.n_bins and mine.window_ells.shape == ref.window_ells.shape
    np.testing.assert_allclose(np.asarray(mine.window), np.asarray(ref.window),
                               rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(np.asarray(mine.bin_centers),
                               np.asarray(ref.bin_centers), rtol=1e-10)
    np.testing.assert_allclose(float(mine.f_sky_eff), ref.f_sky_eff, rtol=1e-12)

    cl = np.concatenate([[0.0, 0.0], 1.0 / np.arange(2, lmax + 1) ** 2.0])
    b_alm = healpy.synalm(cl, lmax=lmax, new=True)
    np.testing.assert_allclose(np.asarray(mine.bb_from_b_alm(jnp.asarray(b_alm))),
                               ref.bb_from_b_alm(b_alm), rtol=1e-10)


def test_masterbb_jax_is_a_pytree():
    """Unlike MasterBB, it has traced leaves and survives pickling."""
    import pickle
    nside, lmax = 16, 24
    m = MasterBBJax.build(jnp.asarray(_smooth_mask(nside)), bin_edges=_edges(lmax),
                          nside=nside, lmax=lmax)
    leaves = jax.tree_util.tree_leaves(m)
    assert leaves, "no traced leaves -- mask would not receive a gradient"
    np.testing.assert_allclose(np.asarray(pickle.loads(pickle.dumps(m)).window),
                               np.asarray(m.window), rtol=0, atol=0)


def test_summary_reports_and_warns_on_conditioning():
    """summary() warns on an ill-conditioned decoupling and stays silent otherwise.

    Conditioning depends on bin width and sky fraction together: at nside=32, lmax=48 and
    delta_l=1, cond(s) is 1.45 at f_sky 0.65 and 2.3e4 at f_sky 0.048 (the mask used here).
    """
    nside, lmax = 32, 48
    npix = healpy.nside2npix(nside)
    lat = 90.0 - np.degrees(healpy.pix2ang(nside, np.arange(npix))[0])
    tight = 1.0 / (1.0 + np.exp(-(np.abs(lat) - 75.0) / 5.0))

    wide_bins = MasterBBJax.build(jnp.asarray(tight),
                                  bin_edges=_edges(lmax, delta_ell=20, low_hi=21),
                                  nside=nside, lmax=lmax).summary()
    assert wide_bins["cond_s"] < 10.0 and not wide_bins["warnings"]

    per_ell = MasterBBJax.build(jnp.asarray(tight),
                                bin_edges=[(x, x) for x in range(2, lmax + 1)],
                                nside=nside, lmax=lmax).summary()
    assert per_ell["cond_s"] > 1e3 and per_ell["warnings"]


# ---------------------------------------------------------------------------
# Non-circular recovery: does the estimator return the spectrum that went in?
# ---------------------------------------------------------------------------


def _recover(mask, edges, nside, lmax, ee_over_bb, n_sims, seed0=1000):
    """Mean recovered C_b^BB over sims, with its SEM, plus both truths."""
    mb = MasterBBJax.build(jnp.asarray(mask), bin_edges=edges, nside=nside,
                           lmax=lmax)
    w_bb, w_ee = np.asarray(mb.window), np.asarray(mb.window_ee)
    cl_bb = np.concatenate([[0.0, 0.0], 1.0 / np.arange(2, lmax + 1) ** 2.0])
    cl_ee = ee_over_bb * cl_bb

    recs = []
    for s in range(n_sims):
        np.random.seed(seed0 + s)  # noqa: NPY002 - healpy.synalm uses the global RNG
        alm_e = (healpy.synalm(cl_ee, lmax=lmax, new=True) if ee_over_bb > 0
                 else np.zeros(healpy.Alm.getsize(lmax), dtype=complex))
        alm_b = healpy.synalm(cl_bb, lmax=lmax, new=True)
        q, u = healpy.alm2map_spin([alm_e, alm_b], nside, 2, lmax)
        recs.append(np.asarray(mb.bb(jnp.asarray(np.stack([q, u])))))
    recs = np.asarray(recs)
    return (recs.mean(axis=0), recs.std(axis=0, ddof=1) / np.sqrt(n_sims),
            w_bb @ cl_bb + w_ee @ cl_ee, w_bb @ cl_bb)


@pytest.mark.slow
def test_recovers_input_bb_b_only():
    """Mean over sims equals the windowed input spectrum, on a B-only sky.

    Truth is ``W @ C_l^theory`` from an analytic input the estimator never sees. Measured at
    120 sims: mean/truth 0.969-1.045, max |mean-truth|/SEM = 1.66; gate 4 SEM.
    """
    nside, lmax = 32, 48
    mean, sem, truth, _ = _recover(_smooth_mask(nside, 25.0, 8.0), _edges(lmax),
                                   nside, lmax, ee_over_bb=0.0, n_sims=120)
    dev = np.abs(mean - truth) / sem
    assert dev.max() < 4.0, f"max deviation {dev.max():.2f} SEM: {mean / truth}"


@pytest.mark.slow
def test_recovers_input_bb_with_e_present_needs_both_windows():
    """With E on the sky the truth is ``W_BB<-BB @ C_BB + W_BB<-EE @ C_EE``.

    A mask couples EE into pseudo-BB through ``M-``. Measured at EE/BB = 300 over 120 sims:
    max deviation 1.25 SEM from the two-window truth (gate 4), while the BB window alone
    misses the two lowest bins by factors of 9.0 and -11.5. Guards the ``C @ Ctilde_EE``
    term in decouple_bb and the ``W_BB<-EE`` return of bandpower_windows_bb.
    """
    nside, lmax = 32, 48
    mean, sem, truth, naive = _recover(_smooth_mask(nside, 25.0, 8.0),
                                       _edges(lmax), nside, lmax,
                                       ee_over_bb=300.0, n_sims=120)
    dev = np.abs(mean - truth) / sem
    assert dev.max() < 4.0, f"max deviation {dev.max():.2f} SEM: {mean / truth}"
    assert np.abs(mean[:2] / naive[:2] - 1.0).max() > 0.5, (
        "the single-window truth is no longer distinguishable -- this test has "
        f"stopped guarding anything (mean/naive = {mean[:2] / naive[:2]})"
    )


# ---------------------------------------------------------------------------
# The mask as a differentiable design coordinate
# ---------------------------------------------------------------------------


def _b_only_qu(nside, lmax, seed=0):
    np.random.seed(seed)  # noqa: NPY002 - healpy.synalm uses the global RNG
    cl = np.concatenate([[0.0, 0.0], 1.0 / np.arange(2, lmax + 1) ** 2.0])
    alm_b = healpy.synalm(cl, lmax=lmax, new=True)
    q, u = healpy.alm2map_spin([np.zeros_like(alm_b), alm_b], nside, 2, lmax)
    return jnp.asarray(np.stack([q, u]))


def _bandpower_sum_of_cut(b_cut, qu, nside, lmax, edges, width=8.0):
    from augr.masking import smooth_gal_cut_mask

    mask = smooth_gal_cut_mask(nside, b_cut, width)
    mb = MasterBBJax.build(mask, bin_edges=edges, nside=nside, lmax=lmax)
    return jnp.sum(mb.bb(qu))


@pytest.mark.slow
def test_grad_through_the_estimator_matches_finite_difference():
    """jax.grad of the bandpower sum w.r.t. the mask cut, against central differences.

    The gradient passes through the sigmoid mask, the spin-0 SHT for W_l, the Wigner
    contraction, both decoupling solves and the spin-2 SHT of the masked map. Measured
    relative error 2.5e-3 / 6.2e-4 / 9.9e-5 at h = 0.5 / 0.25 / 0.1 deg, falling as h^2;
    gate 0.05 at the smallest step, and the error must shrink with h.
    """
    nside, lmax = 32, 48
    edges, qu = _edges(lmax), _b_only_qu(nside, lmax)
    b0 = 25.0

    grad = float(jax.grad(_bandpower_sum_of_cut)(b0, qu, nside, lmax, edges))
    errs = []
    for h in (0.5, 0.25, 0.1):
        fd = (float(_bandpower_sum_of_cut(b0 + h, qu, nside, lmax, edges))
              - float(_bandpower_sum_of_cut(b0 - h, qu, nside, lmax, edges))) / (2 * h)
        errs.append(abs(grad - fd) / abs(fd))
    assert errs[-1] < 0.05, f"grad {grad:.6e} vs FD, rel errors {errs}"
    assert errs[0] > errs[-1], f"FD error should shrink with h: {errs}"


@pytest.mark.slow
def test_grad_through_the_level_set_coordinate():
    """The same along the nested-mask coordinate t of level_set_mask.

    Measured relative agreement with central differences 8.2e-5; gate 0.05.
    """
    from augr.masking import admission_rank, gal_cut_mask, level_set_mask

    nside, lmax = 32, 48
    edges, qu = _edges(lmax), _b_only_qu(nside, lmax)
    rank = admission_rank(
        jnp.stack([gal_cut_mask(nside, c) for c in (10.0, 20.0, 30.0, 40.0)]))

    def scalar(t):
        mb = MasterBBJax.build(level_set_mask(rank, t, 0.4), bin_edges=edges,
                               nside=nside, lmax=lmax)
        return jnp.sum(mb.bb(qu))

    g = float(jax.grad(scalar)(1.5))
    fd = (float(scalar(1.55)) - float(scalar(1.45))) / 0.1
    assert abs(g - fd) / abs(fd) < 0.05, f"grad {g:.6e} vs FD {fd:.6e}"


def test_jit_matches_eager_value_and_grad():
    """jit and eager agree on the value (rtol 1e-6) and the gradient (rtol 1e-4).

    Measured: value bit-identical, gradient relative difference 2.4e-15.
    """
    nside, lmax = 16, 24
    edges, qu = _edges(lmax), _b_only_qu(nside, lmax)
    fn = lambda b: _bandpower_sum_of_cut(b, qu, nside, lmax, edges)  # noqa: E731

    v_eager, g_eager = jax.value_and_grad(fn)(20.0)
    v_jit, g_jit = jax.jit(jax.value_and_grad(fn))(20.0)
    np.testing.assert_allclose(float(v_jit), float(v_eager), rtol=1e-6)
    np.testing.assert_allclose(float(g_jit), float(g_eager), rtol=1e-4)


def test_f_sky_eff_is_differentiable_in_the_mask():
    """f_sky_eff = <w^2>^2/<w^4> has a finite, negative gradient in the cut latitude.

    masking.f_sky_of returns a Python float, so it cannot be differentiated.
    """
    from augr.masking import smooth_gal_cut_mask

    nside, lmax = 16, 24

    def f_sky(b_cut):
        mb = MasterBBJax.build(smooth_gal_cut_mask(nside, b_cut, 8.0),
                               bin_edges=_edges(lmax), nside=nside, lmax=lmax)
        return mb.f_sky_eff

    g = float(jax.grad(f_sky)(25.0))
    assert np.isfinite(g) and g < 0.0, g


def test_beam_matches_namaster_nmtfield_beam():
    """B_l^2 on the column axis reproduces NmtField(beam=...).

    Measured 1.1e-15 relative to the window peak; gate 1e-10. MASTER has no Monte-Carlo
    transfer to absorb the beam, so an omitted beam biases the spectrum low.
    """
    nmt = pytest.importorskip("pymaster")
    nside, lmax = 16, 24
    mask = _smooth_mask(nside)
    edges = [(lo, lo + 5) for lo in range(2, lmax - 4, 6)]
    b_ell = healpy.gauss_beam(np.radians(1.0), lmax=lmax)

    mine = MasterBBJax.build(jnp.asarray(mask), bin_edges=edges, nside=nside,
                             lmax=lmax, beam_bl=jnp.asarray(b_ell))

    z = np.zeros(healpy.nside2npix(nside))
    fld = nmt.NmtField(mask, [z, z], spin=2, lmax=lmax, beam=b_ell)
    bpws = -np.ones(lmax + 1, dtype=int)
    for i, (lo, hi) in enumerate(edges):
        bpws[lo:hi + 1] = i
    bins = nmt.NmtBin(bpws=bpws, ells=np.arange(lmax + 1),
                      weights=np.ones(lmax + 1), lmax=lmax)
    ref = np.asarray(nmt.NmtWorkspace.from_fields(fld, fld, bins)
                     .get_bandpower_windows())[3, :, 3, :]
    np.testing.assert_allclose(np.asarray(mine.window), ref, rtol=1e-10, atol=1e-14)


def test_omitting_the_beam_biases_the_recovered_spectrum_low():
    """A missing beam biases the bandpowers low, by a factor ~3 in the top bin.

    Measured recovered/truth in the top bin at a 3 deg beam: 0.995 with the beam, 0.356
    without; gates |ratio - 1| < 0.2 and ratio < 0.6. The bandpower window does not show it
    (max 2% change even at 10 deg), because B_l^2 appears in both its numerator and the
    binned inverse.
    """
    nside, lmax = 32, 48
    mask = _smooth_mask(nside, 25.0, 8.0)
    edges = _edges(lmax)
    b_ell = healpy.gauss_beam(np.radians(3.0), lmax=lmax)
    cl = np.concatenate([[0.0, 0.0], 1.0 / np.arange(2, lmax + 1) ** 2.0])

    np.random.seed(0)  # noqa: NPY002 - healpy.synalm uses the global RNG
    alm = healpy.almxfl(healpy.synalm(cl, lmax=lmax, new=True), b_ell)
    q, u = healpy.alm2map_spin([np.zeros_like(alm), alm], nside, 2, lmax)
    qu = jnp.asarray(np.stack([q, u]))

    kw = dict(bin_edges=edges, nside=nside, lmax=lmax)
    with_beam = MasterBBJax.build(jnp.asarray(mask), beam_bl=jnp.asarray(b_ell), **kw)
    without = MasterBBJax.build(jnp.asarray(mask), **kw)
    truth = np.asarray(with_beam.window @ cl)

    r_with = np.asarray(with_beam.bb(qu)) / truth
    r_without = np.asarray(without.bb(qu)) / truth
    assert abs(r_with[-1] - 1.0) < 0.2, r_with
    assert r_without[-1] < 0.6, (
        f"omitting the beam no longer biases the top bin (ratio {r_without[-1]:.3f})"
        " -- this tripwire has gone stale"
    )


def _linearized_residual_avals(lmax, remat):
    """Shapes/dtypes of the residuals the linearized coupling build stores for reverse mode."""
    w = jnp.linspace(1.0, 0.5, 3 * lmax + 1)
    fn = lambda wl: coupling_matrices(wl, lmax=lmax, remat=remat)  # noqa: E731
    cotangent_fn = jax.linearize(fn, w)[1]
    return [v.aval for v in jax.make_jaxpr(cotangent_fn)(w).jaxpr.constvars]


def test_coupling_remat_drops_the_stacked_wigner_table_from_the_tape():
    """remat=True removes the 3-D Wigner table from the reverse-mode residuals.

    Checked in the jaxpr because ``remat`` does not change values. Without checkpointing,
    the scan stacks the ``(l1, l2, l3)`` table, ``8 (lmax+1)^2 (2 lmax+1)`` bytes (58 GB at
    lmax=1536).
    """
    for lmax in (16, 32):
        off = _linearized_residual_avals(lmax, remat=False)
        on = _linearized_residual_avals(lmax, remat=True)

        stacked = [a for a in off if a.ndim == 3]
        assert stacked, f"lmax={lmax}: control arm holds no 3-D residual"
        assert stacked[0].shape == (lmax + 1, lmax + 1, 2 * lmax + 1)
        assert not [a for a in on if a.ndim == 3], (
            f"lmax={lmax}: remat=True still stacks a 3-D residual "
            f"{[a.shape for a in on if a.ndim == 3]}"
        )

        nbytes = lambda avals: sum(  # noqa: E731
            int(np.prod(a.shape)) * a.dtype.itemsize for a in avals
        )
        # The control arm follows the closed-form size in the docstring.
        assert nbytes(off) == pytest.approx(
            8 * (lmax + 1) ** 2 * (2 * lmax + 1), rel=0.05
        )
        assert nbytes(on) < nbytes(off) / 20


def test_coupling_remat_is_numerically_transparent():
    """Values are bit-identical; the gradient moves only by ulps, from re-fused recompute.

    Measured worst relative gradient difference over lmax in {16, 32, 48, 64}: 2.6e-16;
    gate 1e-15.
    """
    for lmax in (16, 32):
        w = jnp.linspace(1.0, 0.5, 3 * lmax + 1)
        off = coupling_matrices(w, lmax=lmax, remat=False)
        on = coupling_matrices(w, lmax=lmax, remat=True)
        for a, b in zip(off, on, strict=True):
            assert np.array_equal(np.asarray(a), np.asarray(b))

        def total(wl, remat, lmax=lmax):
            mp, mm = coupling_matrices(wl, lmax=lmax, remat=remat)
            return mp.sum() + mm.sum()

        g_off = np.asarray(jax.grad(total)(w, False))
        g_on = np.asarray(jax.grad(total)(w, True))
        nz = np.abs(g_off) > 0
        assert nz.any()
        rel = np.max(np.abs(g_on[nz] - g_off[nz]) / np.abs(g_off[nz]))
        assert rel < 1e-15, f"lmax={lmax}: gradient moved {rel:.3e}"


def test_mask_power_spectrum_agrees_across_sht_backends_above_the_band_limit():
    """Mask W_l and coupling matrices agree between ducc and jht above jht's band limit.

    ``MasterBBJax.build`` takes ``W_l`` to ``lmax_mask = 3 * nside - 1``, twice the
    ``1.5 * nside`` ceiling above which jht warns that its accuracy is not validated. For a
    |b|-cut mask the coupling matrices still agree to 1e-13.

    Scope: this mask has ~1e-20 of its peak power above the ceiling. A mask with real
    small-scale structure (point-source holes, apodization near the pixel scale) is not
    covered.
    """
    pytest.importorskip("ducc0")
    pytest.importorskip("jht")
    import jax.numpy as jnp

    from augr import masking as mk
    from augr import sht
    from augr.pseudo_cl_jax import coupling_matrices, mask_power_spectrum

    nside, lmax = 32, 48
    lmax_mask = 3 * nside - 1
    ceiling = int(1.5 * nside)
    assert lmax_mask > ceiling, "fixture must actually exceed the band-limit ceiling"

    mask = jnp.asarray(mk.galactic_mask(nside, 0.6))
    w = {}
    for backend in ("ducc", "jht"):
        with sht.sht_backend(backend):
            w[backend] = np.asarray(
                mask_power_spectrum(mask, nside=nside, lmax_mask=lmax_mask)
            )

    peak = np.abs(w["ducc"]).max()
    above = np.abs(w["jht"] - w["ducc"])[ceiling + 1 :].max() / peak
    assert above < 1e-14, f"above-band W_l disagreement {above:.2e}"

    # The (2l+1) sum rule is the weighted integral the coupling build consumes.
    ell = np.arange(lmax_mask + 1)
    sums = [float(np.sum((2 * ell + 1) * w[b])) for b in ("ducc", "jht")]
    assert sums[0] == pytest.approx(sums[1], rel=1e-13)

    m_d = coupling_matrices(jnp.asarray(w["ducc"]), lmax=lmax)
    m_j = coupling_matrices(jnp.asarray(w["jht"]), lmax=lmax)
    for name, a, b in zip(("M+", "M-"), m_d, m_j, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        rel = np.abs(a - b).max() / np.abs(a).max()
        assert rel < 1e-13, f"{name} differs by {rel:.2e} between SHT backends"
