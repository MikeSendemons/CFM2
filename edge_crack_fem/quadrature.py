# quadrature.py — Gauss–Legendre integration points and weights
import numpy as np

_G = {
    1: (np.array([0.0]),                     np.array([2.0])),
    2: (np.array([-0.5773502692, 0.5773502692]), np.array([1.0, 1.0])),
    3: (np.array([-0.7745966692, 0.0, 0.7745966692]),
        np.array([0.5555555556, 0.8888888889, 0.5555555556])),
}


def gauss_2d(n=3):
    """Generate (xi, eta, weight) for n×n Gauss quadrature."""
    p, w = _G[n]
    for i in range(n):
        for j in range(n):
            yield p[i], p[j], w[i] * w[j]
