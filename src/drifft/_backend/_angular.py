"""Generate lattice-corrected angular binomial CDF coefficients on the host."""

from collections import defaultdict
from fractions import Fraction
from functools import cache, lru_cache
from math import comb, factorial

# At each epsilon degree a density polynomial is sparse in cot(theta) and
# the formal cumulant variable t. A t power k represents He_k(y) phi(y).
type _Density = dict[tuple[int, int], Fraction]


def _density_series(order: int) -> list[_Density]:
    """Exponentiate the Bernoulli cumulants and apply the midpoint lattice factor."""
    cumulants = []
    cumulant = {0: 1}  # Standardized variance.
    for r in range(2, order + 2):
        # a_(r+1) = r*c*a_r - (1+c^2)*a_r'.
        following: dict[int, int] = defaultdict(int)
        for power, value in cumulant.items():
            following[power + 1] += (r - power) * value
            if power:
                following[power - 1] -= power * value
        cumulant = following
        cumulants.append(cumulant)

    continuous: list[_Density] = [{(0, 0): Fraction(1)}]
    for n in range(1, order + 1):
        # For E=exp(L), n E_n = sum_j j L_j E_(n-j).
        terms: _Density = defaultdict(Fraction)
        for j in range(1, n + 1):
            scale = Fraction(j, n * factorial(j + 2))
            for power, value in cumulants[j - 1].items():
                for (d, k), coeff in continuous[n - j].items():
                    terms[d + power, k + j + 2] += scale * value * coeff
        continuous.append(terms)

    # The half-count CDF needs midpoint corrections at every even order.
    # x/sinh(x) is the reciprocal of sum_r x^(2r)/(2r+1)!,
    # with x = epsilon*t*sqrt(1+c^2).
    midpoint = [Fraction(1)]
    for r in range(1, order // 2 + 1):
        midpoint.append(
            -sum(
                (midpoint[r - j] / factorial(2 * j + 1) for j in range(1, r + 1)),
                start=Fraction(),
            )
        )
    result = []
    for n in range(order + 1):
        terms = defaultdict(Fraction)
        for r in range(n // 2 + 1):
            for h in range(r + 1):
                scale = midpoint[r] * comb(r, h)
                for (d, k), coeff in continuous[n - 2 * r].items():
                    terms[d + 2 * h, k + 2 * r] += scale * coeff
        result.append(terms)
    return result


def _displacement_powers(order: int):
    """Tabulate (y-z)^m/m! by epsilon and cotangent degree.

    At epsilon degree j the z power is always j+m. The odd-degree terms
    carry one cotangent from c*(1-cos(epsilon*z))/epsilon.
    """
    powers = [{(0, 0): Fraction(1)}]
    for m in range(1, order + 1):
        terms: dict[tuple[int, int], Fraction] = defaultdict(Fraction)
        for (e, power), coeff in powers[-1].items():
            for j in range(1, order - e + 1):
                factor = Fraction((-1) ** (j // 2), m * factorial(j + 1))
                terms[e + j, power + j % 2] += factor * coeff
        powers.append(terms)
    return powers


@cache
def _hermite_product(power: int, degree: int) -> dict[int, int]:
    """Express z^power He_degree(z) using z He_k = He_(k+1) + k He_(k-1)."""
    if power == 0:
        return {degree: 1}
    terms: dict[int, int] = defaultdict(int)
    for k, coeff in _hermite_product(power - 1, degree).items():
        terms[k + 1] += coeff
        if k:
            terms[k - 1] += k * coeff
    return terms


@lru_cache(maxsize=17)
def angular_coefficients(order: int) -> tuple[tuple[int, int, int, float], ...]:
    """Return (n, d, k, weight) for epsilon^n c^d He_k(z) phi(z) CDF terms.

    The leading normal CDF is separate. Coefficients are combined as exact
    rationals before conversion to float64 at the host/device boundary.
    """
    if isinstance(order, bool) or not isinstance(order, int) or not 0 <= order <= 16:
        raise ValueError("angular order must be an integer between 0 and 16")
    density = _density_series(order)
    shifts = _displacement_powers(order)

    # Integrating He_k*phi gives -He_(k-1)*phi. Each further derivative
    # raises the Hermite degree and changes sign. For the Gaussian, the same
    # formula applies starting from the first derivative of Phi.
    series: dict[tuple[int, int, int, int], Fraction] = defaultdict(Fraction)
    for n, polynomial in enumerate(density):
        for m in range(order - n + 1):
            for (e, r), displacement in shifts[m].items():
                if n + e > order or n + e == 0:
                    continue
                for (d, k), coeff in polynomial.items():
                    series[n + e, d + r, e + m, k + m - 1] += (
                        (-1) ** (m + 1) * coeff * displacement
                    )

    output: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
    for (n, d, power, degree), coeff in series.items():
        if coeff:
            for k, multiplier in _hermite_product(power, degree).items():
                output[n, d, k] += coeff * multiplier
    return tuple((*key, float(value)) for key, value in sorted(output.items()) if value)
