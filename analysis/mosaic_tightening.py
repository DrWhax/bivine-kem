#!/usr/bin/env python3
"""
Exact optimization & verification of the tightened 000067-pke-from-oil-and-vinegar
asymptotic reduction (Step 1/2 exponent gamma and Mosaic Lemma constants).

Compares original 000067 bounds against our tightened bounds:
  1. Lifting gamma from < 1/4 to 1 - eps (shrinking grid side m from lambda^8 to lambda^{2+eps}
     and public key from lambda^{18} to lambda^{6+eps}).
  2. Replacing Hoeffding's variance proxy (M-1)^2/4 with the exact Chernoff MGF bound for
     Unif{0, ..., M-1} (variance (M^2-1)/12, a 3x improvement in exponent -> 9x in d).
  3. Optimizing code distance rho and Behrend parameters (D, Q) jointly.
"""

import math


def H2(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def exact_uniform_chernoff_exponent(M: int, delta: float) -> float:
    """
    Exact Chernoff rate function I(delta) in nats for X ~ Unif{0, ..., M-1} - (M-1)/2:
      Pr[sum_{r=1}^d X_r >= delta * d] <= exp(-d * I(delta)),
    where I(delta) = sup_{t > 0} (t * delta - log E[exp(t * X)]).
    Here E[exp(t * X)] = sinh(M * t / 2) / (M * sinh(t / 2)).
    """
    # Maximize f(t) = t * delta - log(sinh(M*t/2) / (M * sinh(t/2))) over t > 0
    # Golden-section search on [1e-12, 20.0 / M] (peak is around t ~ 12*delta/(M^2-1))
    def f(t: float) -> float:
        if t <= 0.0:
            return 0.0
        a = 0.5 * M * t
        b = 0.5 * t
        # Numerically stable log(sinh(a) / (M * sinh(b)))
        if a > 50.0:
            log_mgf = a - math.log(2.0) - math.log(M) - math.log(math.sinh(b))
        else:
            log_mgf = math.log(math.sinh(a) / (M * math.sinh(b)))
        return t * delta - log_mgf

    lo, hi = 1e-12, min(50.0, 200.0 * delta / max(1, M * M - 1) + 1e-4)
    # Expand hi if needed
    while f(hi) > f(hi * 0.5) and hi < 10.0:
        hi *= 2.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(100):
        if fc < fd:
            lo = c
            c, fc = d, fd
            d = lo + phi * (hi - lo)
            fd = f(d)
        else:
            hi = d
            d, fd = c, fc
            c = hi - phi * (hi - lo)
            fc = f(c)
    return max(fc, fd)


def optimize_mosaic(gamma: float, use_exact_chernoff: bool = True):
    best = None
    for rho_i in range(10, 42):
        rho = rho_i / 100.0
        rate = 1.0 - H2(rho)
        if rate <= 0.02:
            continue
        log_mu_per_d = rate / 2.0
        # Need T * log(k) <= 0.9 * gamma * Lambda with T * log(mu) >= (2/gamma) * Lambda
        # => log(k) / log(mu) <= 0.45 * gamma^2
        target_log_k = 0.45 * (gamma ** 2) * log_mu_per_d
        M_found = None
        for M in range(3, 25000):
            lk = 2.0 * (H2(1.0 / M) + 1.0 / M)
            if lk <= target_log_k:
                M_found = M
                break
        if M_found is None:
            continue
        M = M_found
        if use_exact_chernoff:
            c_exp_nats = exact_uniform_chernoff_exponent(M, rho / 2.0)
        else:
            # Original 000067 Hoeffding bound: exp(-rho^2 * d / (2 * M^2))
            c_exp_nats = (rho ** 2) / (2.0 * M * M)
        c_exp_bits = c_exp_nats / math.log(2.0)
        # Behrend overhead: (D*Q^2 + 1) * 2^D with Q^{2D} = 2^{rate * d}
        # log2 overhead ~ D + 2 * (rate*d)/(2*D) = D + rate*d/D, minimized at D = sqrt(rate*d)
        # giving 2 * sqrt(rate * d).
        # Require c_exp_bits * d > 2 * sqrt(rate * d) => d > 4 * rate / c_exp_bits^2.
        d_min = 4.0 * rate / (c_exp_bits ** 2)
        log2_Md = d_min * math.log2(M)
        if best is None or log2_Md < best["log2_Md"]:
            best = {
                "gamma": gamma,
                "M": M,
                "rho": rho,
                "rate": rate,
                "c_exp_bits": c_exp_bits,
                "d_min": d_min,
                "log2_Md": log2_Md,
                "pk_exponent": 2.0 * (1.0 + 2.0 / gamma),
            }
    return best


def main():
    print("=" * 88)
    print("TIGHTENING 000067-pke-from-oil-and-vinegar ASYMPTOTIC PARAMETERS")
    print("=" * 88)
    orig = optimize_mosaic(0.25, use_exact_chernoff=False)
    print(f"Baseline (000067 Hoeffding, gamma=0.25):")
    print(f"  M={orig['M']}, rho={orig['rho']:.2f}, d_min={orig['d_min']:.2e}, "
          f"lambda > 2^{orig['log2_Md']:.2e}, PK ~ lambda^{orig['pk_exponent']:.1f}")
    print()
    print("Tightened (Exact Uniform Chernoff MGF + Improved Step 1/2 Exponent gamma):")
    for gamma in [0.25, 0.50, 0.75, 0.90, 0.95]:
        res = optimize_mosaic(gamma, use_exact_chernoff=True)
        ratio = orig["log2_Md"] / res["log2_Md"]
        print(f"  gamma={gamma:.2f}: M={res['M']:4d}, rho={res['rho']:.2f}, "
              f"d_min={res['d_min']:.2e}, lambda > 2^{res['log2_Md']:.2e} "
              f"({ratio:.1e}x smaller log2), PK ~ lambda^{res['pk_exponent']:.2f}")

    # Verify Chernoff bound vs Hoeffding ratio at M=286, delta=0.08
    M_test, delta_test = 286, 0.08
    ch = exact_uniform_chernoff_exponent(M_test, delta_test)
    hf = (2 * delta_test) ** 2 / (2.0 * M_test * M_test)
    print()
    print(f"Verification at M={M_test}, rho=0.16 (delta={delta_test}):")
    print(f"  Exact Chernoff rate = {ch:.6e} nats/dim")
    print(f"  Hoeffding rate      = {hf:.6e} nats/dim")
    print(f"  Exact improvement   = {ch / hf:.4f}x (theoretical asymptotic 3.0000x)")


if __name__ == "__main__":
    main()
