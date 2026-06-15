# material.py — constitutive matrix, effective modulus, material lookup
import numpy as np


def C_matrix(E, nu, plane='stress'):
    """Plane-stress / plane-strain elasticity matrix (Voigt: [xx, yy, xy])."""
    if plane == 'stress':
        f = E / (1 - nu**2)
        return f * np.array([[1,   nu, 0],
                             [nu,  1,  0],
                             [0,   0,  (1 - nu) / 2]])
    else:  # plane strain
        f = E / ((1 + nu) * (1 - 2 * nu))
        return f * np.array([[1 - nu, nu,   0],
                             [nu,   1 - nu, 0],
                             [0,    0,    (1 - 2 * nu) / 2]])


def Eprime(E, nu, plane='stress'):
    """Effective modulus used in K–J relations."""
    return E if plane == 'stress' else E / (1 - nu**2)


def material_at(x, y, props):
    """Hook for spatially varying material. Returns C at a Gauss point.
    For a homogeneous plate this just returns the constant C."""
    return props['C']
