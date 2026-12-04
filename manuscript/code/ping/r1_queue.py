"""TN0486 R1 declared queue: every stage's case identities as the specification fixes them.

Stage 1 is fully explicit. Stages 2-4 are templates whose selected input, settings and couplings are instantiated
mechanically from the preceding stage's validated results; the template fixes the maximum count and dimensions
used by the forecast.
"""
import r1_core as rc

S1_STEPS = (5e-4, 2.5e-4, 6.25e-5)
S1_PROBE_STEPS = (2.5e-4, 6.25e-5)
S3_STEPS = (2.5e-4, 1.25e-4)
S4_STEPS = (2.5e-4, 1.25e-4)
ELL_S2 = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9)
ELL_S3 = (0.003, 0.01, 0.03)
ALPHAS = (0, 1)
BETAS = (0.0, 0.5)
IC_S3 = (1401, 1402)
NOISE_S4 = (1701, 1702)


def stage1():
    out = []
    for mu in rc.MU:
        if mu > 0:
            for amp in (0.01, 2.0):
                for dt in S1_STEPS:
                    out.append(dict(stage=1, kind="cycle", mu=mu, amp_over_R=amp, dt=dt, T=60.0))
        else:
            for amp in (0.001, 0.3):
                for dt in S1_STEPS:
                    out.append(dict(stage=1, kind="ringdown", mu=mu, amp_over_Rplus1=amp, dt=dt, T=10.0 / abs(mu)))
    for mu in rc.MU:
        for sign in (+1, -1):
            for dt in S1_PROBE_STEPS:
                out.append(dict(stage=1, kind="probe", mu=mu, sign=sign, dt=dt, T=20.0))
    return out


def stage2_counts():
    """Equilibria per input: two beta values times (one shared zero-coupling case + two alphas times seven nonzero ells);
    at most 12 bisections per subcritical (input, alpha, beta) branch."""
    per_input = len(BETAS) * (1 + len(ALPHAS) * (len(ELL_S2) - 1))
    sub_branches = 3 * len(ALPHAS) * len(BETAS)
    return dict(equilibria=6 * per_input, bisections_max=12 * sub_branches, quadrature_nodes=16 + 32 + 64,
                compact_full_checks_freqs=5)


def stage3():
    auto = [dict(stage=3, kind="autonomous", alpha=a, beta_over_H=b, ell=l, ic=ic, dt=dt, T=300.0)
            for a in ALPHAS for b in BETAS for l in ELL_S3 for ic in IC_S3 for dt in S3_STEPS]
    ctrl = [dict(stage=3, kind="matched_control", slot=s, ic=ic, dt=dt, T=300.0) for s in range(4) for ic in IC_S3 for dt in S3_STEPS]
    sub = [dict(stage=3, kind="subcritical_return", slot=s, ic=ic, arm=arm, dt=dt, T_max=200.0)
           for s in range(2) for ic in IC_S3 for arm in ("connected", "disconnected") for dt in S3_STEPS]
    return auto, ctrl, sub


def stage4():
    return [dict(stage=4, kind="linear", slot=s, noise=key, dt=dt, T=2100.0) for s in range(2) for key in NOISE_S4 for dt in S4_STEPS]


def counts():
    a, c, s = stage3()
    return dict(stage1=len(stage1()), stage1_simulated_s=sum(x["T"] for x in stage1()), **{f"stage2_{k}": v for k, v in stage2_counts().items()},
                stage3_autonomous=len(a), stage3_controls=len(c), stage3_subcritical=len(s), stage4_jobs=len(stage4()))
