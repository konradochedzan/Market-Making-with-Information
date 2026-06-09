from math import log, sqrt, exp, erf

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def black_scholes_price(
    S: float,
    K: float,
    r: float,
    sigma: float,
    tau: float,
    option_type: str = "call",
    q: float = 0.0,
    min_tau: float = 1e-8,
) -> float:
    """
    Black–Scholes price for a European call/put with continuous dividend yield q.
    - S: spot (underlying) price
    - K: strike
    - r: risk-free rate (discounting rate)
    - sigma: (implied) volatility
    - tau: time-to-maturity
    - option_type: "call" or "put"
    - q: dividend yield
    """
    S = float(S)
    K = float(K)
    r = float(r)
    q = float(q)
    sigma = float(sigma)
    tau = float(tau)
    option_type = str(option_type).lower()

    if tau <= 0.0:
        if option_type == "call":
            return max(S - K, 0.0)
        elif option_type == "put":
            return max(K - S, 0.0)
        else:
            raise ValueError(f"Unknown option_type={option_type}")

    if sigma <= 0.0:
        # Deterministic limit: return discounted intrinsic on the forward
        # (simple stable fallback; BS converges to this as sigma -> 0)
        fwd = S * exp((r - q) * tau)
        if option_type == "call":
            return max(S * exp(-q * tau) - K * exp(-r * tau), 0.0)
        elif option_type == "put":
            return max(K * exp(-r * tau) - S * exp(-q * tau), 0.0)
        else:
            raise ValueError(f"Unknown option_type={option_type}")

    tau_eff = max(tau, float(min_tau))
    vol_sqrt = sigma * sqrt(tau_eff)

    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * tau_eff) / vol_sqrt
    d2 = d1 - vol_sqrt

    if option_type == "call":
        return S * exp(-q * tau_eff) * _norm_cdf(d1) - K * exp(-r * tau_eff) * _norm_cdf(d2)
    elif option_type == "put":
        return K * exp(-r * tau_eff) * _norm_cdf(-d2) - S * exp(-q * tau_eff) * _norm_cdf(-d1)
    else:
        raise ValueError(f"Unknown option_type={option_type}")

def option_payoff(S_T: float, K: float, option_type: str) -> float:
    option_type = str(option_type).lower()
    if option_type == "call":
        return max(float(S_T) - float(K), 0.0)
    elif option_type == "put":
        return max(float(K) - float(S_T), 0.0)
    else:
        raise ValueError(f"Unknown option_type={option_type}")