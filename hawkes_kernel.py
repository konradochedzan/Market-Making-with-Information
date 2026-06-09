import numpy as np

def _block_from_norms(ss, ms, bs,
                      sm = None, mm= None, bm= None,
                      sb= None, mb= None, bb= None):
    # Toeplitz by size bin: diagonal strongest, adjacent weaker, far weakest
    if sm == None or mm == None or bm == None or sb == None or mb == None or bb == None:
        diag, near, far = ss, ms, bs
        return np.array([[diag, near, far],
                        [near, diag, near],
                        [far, near, diag]], dtype=np.float64)
    else:
        return np.array([[ss, sm, sb],
                        [sm, mm, mb],
                        [sb, mb, bb]], dtype=np.float64)

def _alphas_from_block(A_block, beta_all, w, H):
    """
    A_block: (K,K) target integrated norm over [0, H]
    beta_all: (R,) decay rates
    w: (R,) mixture weights summing to 1
    H: scalar horizon (H = cols * dt)
    """
    K = A_block.shape[0]
    R = beta_all.shape[0]
    out = np.zeros((K, K, R), dtype=np.float64)
    for r in range(R):
        beta_r = float(beta_all[r])
        corr = 1.0 - np.exp(-beta_r * H)  # truncated integral factor
        if corr <= 0.0:
            raise ValueError("H too small or beta too small for truncated Hawkes calibration.")
        out[..., r] = w[r] * A_block * beta_r / corr
    return out

def _alphas_from_block_ogata(A_block, beta_all, w):
    """
    A_block: (K,K) target branching matrix (i.e., integrated norm over [0, inf))
    beta_all: (R,) decay rates
    w: (R,) mixture weights, sum to 1

    """
    A_block = np.asarray(A_block, dtype=np.float64)
    beta_all = np.asarray(beta_all, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)

    assert A_block.ndim == 2
    assert beta_all.ndim == 1
    assert w.ndim == 1
    assert beta_all.shape[0] == w.shape[0], "beta_all and w must have same length"
    assert np.isclose(w.sum(), 1.0), "mixture weights w must sum to 1"

    K = A_block.shape[0]
    R = beta_all.shape[0]
    out = np.zeros((K, K, R), dtype=np.float64)

    for r in range(R):
        beta_r = float(beta_all[r])
        out[..., r] = w[r] * A_block * beta_r

    return out