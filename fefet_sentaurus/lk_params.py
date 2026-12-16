#!/usr/bin/env python3
"""
lk_params.py - Landau-Khalatnikov (LK / GLK) parameter helper for ferroelectric
Si-doped HfO2, with conversion to Sentaurus Device (cm-based) units.

Convention used everywhere in this folder (Landau-Devonshire form, the same one
used by Lizzit & Esseni, ESSDERC 2021, for 10 nm Si:HfO2):

    free energy   f(P) = alpha P^2 + beta P^4 + gamma P^6 - E P   (+ (g/2)|grad P|^2 in GLK)
    static        E_LK(P) = 2 alpha P + 4 beta P^3 + 6 gamma P^5
    dynamics      rho dP/dt = E - E_LK(P)                        (+ g lap(P) in GLK)

If your Sentaurus manual writes f = alpha/2 P^2 + beta/4 P^4 + gamma/6 P^6, use
--half-convention: it prints alpha*2, beta*4, gamma*6 for pasting.

Pure Python 3, no packages needed.

Examples
    python3 lk_params.py                         # report for the recommended Si:HfO2 set
    python3 lk_params.py --pr 20 --ec 1.1        # alpha, beta from measured Pr [uC/cm2], Ec [MV/cm]
    python3 lk_params.py --pr 20 --ec 1.1 --gamma 9.59e10   # same, keeping a chosen gamma [SI]
    python3 lk_params.py --loop loop.csv         # also write the single-domain P-E / D-E loop
    python3 lk_params.py --grains 10 --sigma 0.15 --seed 1  # per-grain Ec spread (.par snippet)
"""
import argparse
import math
import random

EPS0 = 8.8541878128e-12  # F/m

# Recommended Si:HfO2 set (SI units): 10 nm Si:HfO2 MFM capacitor,
# D. Lizzit and D. Esseni, ESSDERC 2021 (arXiv:2209.05133).
SET_A = dict(alpha=-5.37e8,    # m/F
             beta=9.62e8,      # m^5/(F C^2)
             gamma=9.59e10,    # m^9/(F C^4)
             rho=30.0)         # Ohm m

# SI -> Sentaurus (cm-based) conversion factors
TO_CM = dict(alpha=1e2,   # m/F           -> cm/F
             beta=1e10,   # m^5/(F C^2)   -> cm^5/(F C^2)
             gamma=1e18,  # m^9/(F C^4)   -> cm^9/(F C^4)
             rho=1e2,     # Ohm m         -> Ohm cm
             g=1e6)       # m^3/F         -> cm^3/F


def e_lk(p, a, b, c):
    return 2 * a * p + 4 * b * p ** 3 + 6 * c * p ** 5


def de_lk(p, a, b, c):
    return 2 * a + 12 * b * p ** 2 + 30 * c * p ** 4


def _pos_root(qa, qb, qc):
    """Positive root x of qa x^2 + qb x + qc = 0, for qc < 0 <= qa (exactly one)."""
    if qa == 0:
        return -qc / qb
    d = math.sqrt(qb * qb - 4 * qa * qc)
    return (2 * qc) / (-qb - d) if qb >= 0 else (-qb + d) / (2 * qa)


def remanent(a, b, c):
    """Pr [C/m^2]: E_LK(Pr) = 0 on the stable branch."""
    return math.sqrt(_pos_root(6 * c, 4 * b, 2 * a))


def coercive(a, b, c):
    """(Ec [V/m], Pc [C/m^2]): turning point dE_LK/dP = 0 (single-domain, quasi-static)."""
    pc = math.sqrt(_pos_root(30 * c, 12 * b, 2 * a))
    return abs(e_lk(pc, a, b, c)), pc


def most_negative_slope(a, b, c, n=4000):
    """Most negative dE_LK/dP inside the negative-capacitance region |P| < Pc."""
    _, pc = coercive(a, b, c)
    return min(de_lk(pc * i / n, a, b, c) for i in range(n + 1))


def from_pr_ec(pr, ec, gamma=0.0):
    """alpha, beta [SI] that give remanent pr [C/m^2] and coercive field ec [V/m]."""
    if gamma == 0.0:
        k = 3 * math.sqrt(3) * ec
        return -k / (4 * pr), k / (8 * pr ** 3)
    # alpha(beta) enforces Pr; bisection on beta enforces Ec (Ec grows with beta).
    def alpha_of(beta):
        return -2 * beta * pr ** 2 - 3 * gamma * pr ** 4
    lo = -1.5 * gamma * pr ** 2 * (1 - 1e-9)   # alpha -> 0-, Ec -> 0
    hi = max(abs(lo), 1e6)
    while coercive(alpha_of(hi), hi, gamma)[0] < ec:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if coercive(alpha_of(mid), mid, gamma)[0] < ec:
            lo = mid
        else:
            hi = mid
    beta = 0.5 * (lo + hi)
    return alpha_of(beta), beta


def pe_loop(a, b, c, rho, eps_b, emax, freq, cycles=2, keep=4000):
    """Single-domain LK loop under a triangular E(t), implicit Euler + Newton.
    Returns rows (t, E, P, D) of the last cycle and the dynamic (Pr, Ec)."""
    period = 1.0 / freq
    dt = min(period / 20000, 0.25 * rho / abs(most_negative_slope(a, b, c)))
    nstep = int(math.ceil(cycles * period / dt))
    dt = cycles * period / nstep
    stride = max(1, nstep // (cycles * keep))

    def efield(t):
        x = (t / period) % 1.0
        if x < 0.25:
            return emax * 4 * x
        if x < 0.75:
            return emax * (2 - 4 * x)
        return emax * (4 * x - 4)

    p = -remanent(a, b, c)
    rows = []
    t_last = (cycles - 1) * period
    for n in range(1, nstep + 1):
        t = n * dt
        e = efield(t)
        pn = p
        for _ in range(50):
            h = p - pn - dt / rho * (e - e_lk(p, a, b, c))
            hp = 1 + dt / rho * de_lk(p, a, b, c)
            step = -h / hp
            p += step
            if abs(step) < 1e-13:
                break
        if t >= t_last - 1e-15 and (n % stride == 0 or n == nstep):
            rows.append((t - t_last, e, p, p + EPS0 * eps_b * e))

    # dynamic Pr: P where E crosses zero; dynamic Ec: E where P crosses zero
    pr_dyn, ec_dyn = [], []
    for (t0, e0, p0, _), (t1, e1, p1, _) in zip(rows, rows[1:]):
        if e0 * e1 < 0 or e1 == 0:
            pr_dyn.append(abs(p0 + (p1 - p0) * (0 - e0) / (e1 - e0)))
        if p0 * p1 < 0 or p1 == 0:
            ec_dyn.append(abs(e0 + (e1 - e0) * (0 - p0) / (p1 - p0)))
    avg = lambda v: sum(v) / len(v) if v else float('nan')
    return rows, avg(pr_dyn), avg(ec_dyn)


def mfis_check(a, b, c, eps_b, t_fe, t_il, eps_il):
    """Capacitance-matching test for a single-domain MFIS stack.
    C_MOS <= C_IL always, so C_IL < |C_FE,min| means the negative-capacitance
    branch is stabilised everywhere: no hysteresis (NCFET, not memory)."""
    c_il = EPS0 * eps_il / t_il
    dpde = 1.0 / most_negative_slope(a, b, c)          # negative, F/m
    c_fe = (dpde + EPS0 * eps_b) / t_fe                # F/m^2, negative if NC survives
    t_fe_min = (abs(dpde) - EPS0 * eps_b) / c_il       # FE thickness for hysteresis
    return c_il, c_fe, t_fe_min


def report(a, b, c, rho, g, eps_b, args, title):
    ec, pc = coercive(a, b, c)
    pr = remanent(a, b, c)
    chi_pr = 1.0 / (EPS0 * de_lk(pr, a, b, c))
    # field needed to reach a given E: solve E_LK(P) = 3 MV/cm on the upper branch
    e3 = 3e8
    lo, hi = pr, 2 * pr
    while e_lk(hi, a, b, c) < e3:
        hi *= 1.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if e_lk(mid, a, b, c) < e3 else (lo, mid)
    p3 = 0.5 * (lo + hi)
    chi_3 = 1.0 / (EPS0 * de_lk(p3, a, b, c))
    tau = rho / (2 * abs(a))

    k = (2, 4, 6) if args.half_convention else (1, 1, 1)
    print(f"\n=== {title} ===")
    if args.half_convention:
        print("(values below already multiplied by 2, 4, 6 for the alpha/2, beta/4, gamma/6 convention)")
    print(f"{'parameter':<34}{'SI':>14}  {'Sentaurus':>14}  unit (Sentaurus)")
    for name, v, conv, unit in (
            ("alpha  (polar axis)", a * k[0], TO_CM['alpha'], "cm/F"),
            ("beta", b * k[1], TO_CM['beta'], "cm^5/(F*C^2)"),
            ("gamma", c * k[2], TO_CM['gamma'], "cm^9/(F*C^4)"),
            ("rho    (viscosity)", rho, TO_CM['rho'], "Ohm*cm"),
            ("g      (GLK gradient)", g, TO_CM['g'], "cm^3/F")):
        print(f"{name:<34}{v:>14.4e}  {v * conv:>14.4e}  {unit}")
    print("checks (single domain, quasi-static):")
    print(f"  Pr  remanent polarization      = {pr * 100:6.2f} uC/cm^2")
    print(f"  Ec  coercive field             = {ec / 1e8:6.3f} MV/cm   (at P = {pc * 100:.2f} uC/cm^2)")
    print(f"  P at 3 MV/cm                   = {p3 * 100:6.2f} uC/cm^2  (use as P_s in a Preisach deck)")
    print(f"  LK susceptibility at P = Pr    = {chi_pr:6.1f}   (adds to background eps_b = {eps_b:g})")
    print(f"  LK susceptibility at 3 MV/cm   = {chi_3:6.1f}")
    print(f"  tau = rho/(2|alpha|)           = {tau * 1e9:6.1f} ns")
    if g > 0:
        xi = math.sqrt(g / (2 * abs(a)))
        print(f"  GLK correlation length sqrt(g/(2|alpha|)) = {xi * 1e9:.2f} nm -> FE mesh spacing <= ~{xi * 1e9:.2f} nm")

    c_il, c_fe, t_min = mfis_check(a, b, c, eps_b, args.tfe * 1e-9, args.til * 1e-9, args.epsil)
    print(f"MFIS capacitance matching (tFE = {args.tfe:g} nm, IL = {args.til:g} nm, eps_IL = {args.epsil:g}):")
    print(f"  C_IL = {c_il * 100:6.2f} uF/cm^2,  min |C_FE| = {abs(c_fe) * 100:6.2f} uF/cm^2")
    if c_fe >= 0:
        print("  background permittivity hides the negative-capacitance branch")
    elif c_il < abs(c_fe):
        print("  C_IL < |C_FE| -> single-domain LK is STABILISED: steep slope, NO memory window.")
        print(f"  Hysteresis needs tFE > {t_min * 1e9:.1f} nm, or interface trapping / grain-to-grain Ec spread.")
    else:
        print("  C_IL > |C_FE| -> hysteresis (memory window) is possible in a single-domain stack.")

    if args.loop:
        rows, pr_d, ec_d = pe_loop(a, b, c, rho, eps_b, args.emax * 1e8, args.freq)
        with open(args.loop, "w") as fh:
            fh.write("t_s,E_MV_per_cm,P_uC_per_cm2,D_uC_per_cm2\n")
            for t, e, p, d in rows:
                fh.write(f"{t:.6e},{e / 1e8:.6f},{p * 100:.6f},{d * 100:.6f}\n")
        print(f"dynamic loop ({args.freq:g} Hz, +-{args.emax:g} MV/cm): Pr = {pr_d * 100:.2f} uC/cm^2,"
              f" Ec = {ec_d / 1e8:.3f} MV/cm  -> {args.loop}")


def grains(base, n, sigma, seed, g):
    """.par snippet: per-grain scaling s ~ N(1, sigma) of alpha, beta, gamma
    (keeps Pr, scales Ec by s) for FE_1 ... FE_n."""
    rnd = random.Random(seed)
    out = [f"* ---- grain-to-grain Ec spread: s ~ N(1, {sigma}), seed {seed} ----"]
    for i in range(1, n + 1):
        s = max(0.3, rnd.gauss(1.0, sigma))
        out += [f'Region = "FE_{i}" {{',
                "  Polarization {",
                f"    alpha1 =  1.3000e+12   # [cm/F]   (Ec scale s = {s:.3f})",
                f"    alpha2 = {s * base['alpha'] * TO_CM['alpha']: .4e}   # [cm/F]",
                "    beta1  =  0.0000e+00   # [cm^5/(F*C^2)]",
                f"    beta2  = {s * base['beta'] * TO_CM['beta']: .4e}   # [cm^5/(F*C^2)]",
                "    gamma1 =  0.0000e+00   # [cm^9/(F*C^4)]",
                f"    gamma2 = {s * base['gamma'] * TO_CM['gamma']: .4e}   # [cm^9/(F*C^4)]",
                f"    rho    = {base['rho'] * TO_CM['rho']: .4e}   # [Ohm*cm]",
                f"    g1     = {g * TO_CM['g']: .4e}   # [cm^3/F]",
                "    g2     =  0.0000e+00   # [cm^3/F]",
                f"    g6     = {g * TO_CM['g']: .4e}   # [cm^3/F]",
                "  }",
                "}"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", type=float, help="measured remanent polarization [uC/cm^2]")
    ap.add_argument("--ec", type=float, help="measured coercive field [MV/cm]")
    ap.add_argument("--gamma", type=float, default=0.0, help="gamma to keep when fitting Pr/Ec [m^9/(F C^4)]")
    ap.add_argument("--rho", type=float, default=SET_A["rho"], help="viscosity [Ohm m] (default 30)")
    ap.add_argument("--g", type=float, default=1e-10, help="GLK gradient coefficient [m^3/F] (default 1e-10)")
    ap.add_argument("--epsb", type=float, default=10.0, help="background permittivity of the FE (default 10)")
    ap.add_argument("--tfe", type=float, default=10.0, help="FE thickness [nm] for the MFIS check")
    ap.add_argument("--til", type=float, default=1.0, help="interfacial layer thickness [nm]")
    ap.add_argument("--epsil", type=float, default=3.9, help="interfacial layer permittivity")
    ap.add_argument("--loop", help="write the single-domain P-E loop to this CSV file")
    ap.add_argument("--emax", type=float, default=3.0, help="loop amplitude [MV/cm] (default 3)")
    ap.add_argument("--freq", type=float, default=1e3, help="loop frequency [Hz] (default 1 kHz)")
    ap.add_argument("--grains", type=int, default=0, help="print a .par snippet for FE_1..FE_N grains")
    ap.add_argument("--sigma", type=float, default=0.15, help="relative Ec spread for --grains")
    ap.add_argument("--seed", type=int, default=1, help="random seed for --grains")
    ap.add_argument("--half-convention", action="store_true",
                    help="print alpha*2, beta*4, gamma*6 (for f = alpha/2 P^2 + beta/4 P^4 + gamma/6 P^6)")
    args = ap.parse_args()

    if args.pr is not None and args.ec is not None:
        a, b = from_pr_ec(args.pr * 1e-2, args.ec * 1e8, args.gamma)
        base = dict(alpha=a, beta=b, gamma=args.gamma, rho=args.rho)
        title = f"fit to Pr = {args.pr:g} uC/cm^2, Ec = {args.ec:g} MV/cm, gamma = {args.gamma:g}"
    else:
        base = dict(SET_A, rho=args.rho)
        title = "Si:HfO2, Lizzit & Esseni (ESSDERC 2021) calibrated set"
    report(base["alpha"], base["beta"], base["gamma"], base["rho"], args.g, args.epsb, args, title)
    if args.grains:
        print()
        print(grains(base, args.grains, args.sigma, args.seed, args.g))


if __name__ == "__main__":
    main()
