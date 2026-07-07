import numpy as np

# Use a single complex dtype for numpy everywhere.
DTYPE = np.complex128

INV_SQRT2 = 1.0 / np.sqrt(2.0)
H = INV_SQRT2 * np.array([[1, 1], [1, -1]], dtype=DTYPE)

# LAMBDA_PI is the base rotation angle realized by the H/T building blocks:
# cos(LAMBDA_PI) = cos^2(pi/8) = (1 + 1/sqrt2)/2. Because LAMBDA_PI / (2 pi) is
# irrational, the multiples {k * LAMBDA_PI mod 2 pi} densely fill [0, 2 pi).
LAMBDA_PI = np.arccos((1.0 + INV_SQRT2) / 2.0)
TWO_PI = 2.0 * np.pi


class Bloch:
    def __init__(self, alpha: float = 0.0, n: np.ndarray = None, theta: float = 0.0):
        self.alpha = alpha  # global phase
        self.n = n if n is not None else np.array([0.0, 0.0, 1.0])  # unit rotation axis
        self.theta = theta  # rotation angle


def to_bloch(g: np.ndarray) -> Bloch:
    det = np.linalg.det(g)
    alpha = 0.5 * np.angle(det)
    
    su2 = np.exp(-1j * alpha) * g
    cos_half = np.clip(su2[0, 0].real, -1.0, 1.0)
    theta = 2.0 * np.arccos(cos_half)
    sin_half = np.sin(theta / 2.0)
    
    if abs(sin_half) < 1e-12:
        return Bloch(alpha, np.array([0.0, 0.0, 1.0]), theta)
        
    n = np.array([-su2[0, 1].imag, -su2[0, 1].real, -su2[0, 0].imag]) / sin_half
    return Bloch(alpha, n / np.linalg.norm(n), theta)


# n1, n2 are two orthogonal Bloch-sphere axes (n1 . n2 == 0)
_cot_pi8 = 1.0 / np.tan(np.pi / 8.0)
n1 = np.array([-_cot_pi8, 1.0, _cot_pi8])
n2 = np.array([INV_SQRT2, np.sqrt(2.0) * _cot_pi8, -INV_SQRT2])
n1 = n1 / np.linalg.norm(n1)
n2 = n2 / np.linalg.norm(n2)

# frame derived from the axes (given)
a1 = -n1
a2 = -n2
a3 = np.cross(a1, a2)


def n1n2n1_angles(b: Bloch) -> tuple[float, float, float, float]:
    w = np.cos(b.theta / 2.0)
    s = np.sin(b.theta / 2.0)
    
    c1 = s * np.dot(b.n, a1)
    c2 = s * np.dot(b.n, a2)
    c3 = s * np.dot(b.n, a3)

    sum_half = np.arctan2(c1, w)
    diff_half = np.arctan2(c3, c2)
    
    beta = 2.0 * np.arctan2(
        np.sqrt(max(c2**2 + c3**2, 0.0)), 
        np.sqrt(max(w**2 + c1**2, 0.0))
    )
    return sum_half + diff_half, beta, sum_half - diff_half, b.alpha


def approx_angle_with_tolerance(angle: float, tolerance: float) -> int:
    target = angle % TWO_PI
    # Set a robust ceiling to prevent runaway processes
    for k in range(1, 1000000):
        val = (k * LAMBDA_PI) % TWO_PI
        d = abs(val - target)
        if min(d, TWO_PI - d) <= tolerance:
            return k
    raise ValueError("Could not approximate angle within tolerance under iteration cap.")


def decompose_2x2(u: np.ndarray, tolerance: float) -> tuple[int, int, int]:
    b = to_bloch(u)
    alpha, beta, gamma, _gp = n1n2n1_angles(b)
    
    k = approx_angle_with_tolerance(alpha, tolerance)
    l = approx_angle_with_tolerance(beta, tolerance)
    m = approx_angle_with_tolerance(gamma, tolerance)
    
    return k, l, m


# ---------------------------------------------------------------------------
# Single-qubit rotation helpers
# ---------------------------------------------------------------------------

def from_axis_angle(b: Bloch) -> np.ndarray:
    X = np.array([[0, 1], [1, 0]], dtype=DTYPE)
    Y = np.array([[0, -1j], [1j, 0]], dtype=DTYPE)
    Z = np.array([[1, 0], [0, -1]], dtype=DTYPE)
    
    nsig = b.n[0] * X + b.n[1] * Y + b.n[2] * Z
    identity = np.eye(2, dtype=DTYPE)
    
    return np.exp(1j * b.alpha) * (
        np.cos(b.theta / 2.0) * identity - 1j * np.sin(b.theta / 2.0) * nsig
    )


def Rz(theta: float) -> np.ndarray:
    return from_axis_angle(Bloch(0.0, np.array([0.0, 0.0, 1.0]), theta))


def Ry(theta: float) -> np.ndarray:
    return from_axis_angle(Bloch(0.0, np.array([0.0, 1.0, 0.0]), theta))


def euler_angles_zyz(u: np.ndarray) -> tuple[float, float, float, float]:
    alpha = 0.5 * np.angle(np.linalg.det(u))
    su2 = np.exp(-1j * alpha) * u
    
    gamma = 2.0 * np.arccos(np.clip(np.abs(su2[0, 0]), 0.0, 1.0))
    
    if np.abs(np.sin(gamma / 2.0)) < 1e-12:
        beta = np.angle(su2[1, 1]) - np.angle(su2[0, 0])
        delta = 0.0
    else:
        beta = np.angle(su2[1, 0]) - np.angle(su2[0, 0])
        delta = np.angle(su2[1, 0]) + np.angle(su2[0, 0]) + np.pi
        
    return alpha, beta, gamma, delta


def unitary2_sqrt(u: np.ndarray) -> np.ndarray:
    b = to_bloch(u)
    return from_axis_angle(Bloch(b.alpha / 2.0, b.n, b.theta / 2.0))


# ---------------------------------------------------------------------------
# H/T word machinery for approximating a 2x2 unitary in {H, T}
# ---------------------------------------------------------------------------

M1_WORD = [7, 1, 1, 1]
M2_WORD = [2, 1, 1, 1, 6, 1, 7, 1, 5, 1, 1, 1, 2, 1, 1, 1, 2, 1, 7, 1, 6]


def expand_word(word: list[int]) -> str:
    return "".join(("T" if idx % 2 == 0 else "H") * count for idx, count in enumerate(word))


# Statically initialize strings now that expand_word works
M1_STR = expand_word(M1_WORD)
M2_STR = expand_word(M2_WORD)


def gates_to_unitary(gates: str) -> np.ndarray:
    t_mat = np.array([[1, 0], [0, np.exp(1j * np.pi / 4.0)]], dtype=DTYPE)
    res = np.eye(2, dtype=DTYPE)
    
    for char in gates:
        res = res @ (H if char == "H" else t_mat)
    return res


def invert_gates(gates: str) -> str:
    out = []
    for char in reversed(gates):
        out.append("H" if char == "H" else "TTTTTTT")
    return "".join(out)


def power_gates(base: str, k: int) -> str:
    if k == 0:
        return ""
    if k < 0:
        return invert_gates(base) * abs(k)
    return base * k


def approximate_in_ht(u: np.ndarray, error: float) -> str:
    k, l, m = decompose_2x2(u, error)
    return power_gates(M1_STR, k) + power_gates(M2_STR, l) + power_gates(M1_STR, m)