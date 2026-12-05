"""Independent checks for the numeric references used for the optimizer smoke run."""

from math import comb, factorial, gcd, isqrt


def digits_sum(value):
    return sum(map(int, str(value)))


def prime_factors(value):
    factors = []
    divisor = 2
    while divisor * divisor <= value:
        while value % divisor == 0:
            factors.append(divisor)
            value //= divisor
        divisor += 1
    if value > 1:
        factors.append(value)
    return factors


def build_smoke_key_checks():
    ring_masks = range(1 << 10)
    circle_triples = [sum(1 << ((i + j) % 10) for j in range(3)) for i in range(10)]
    triples = ((a, b, 300 - a - b) for a in range(301) for b in range(301 - a))
    square_sums = [2, 3]
    for _ in range(2, 8):
        square_sums.append(3 * square_sums[-1] - square_sums[-2])
    return {
        ("aime_hist", "2014-II-9"): sum(any(m & t == t for t in circle_triples) for m in ring_masks),
        ("aime_hist", "2022-II-10"): sum(comb(comb(n, 2), 2) for n in range(3, 41)) % 1000,
        ("aime_hist", "2015-I-8"): next(n for n in range(1, 10000) if digits_sum(n) == digits_sum(n + 864) == 20),
        ("aime_hist", "2016-I-12"): next(m for m in range(1, 1000) if len(prime_factors(m * m - m + 11)) >= 4),
        ("aime_hist", "2024-II-11"): sum(
            (a + b + c) * (a * b + a * c + b * c) - 3 * a * b * c == 6_000_000 for a, b, c in triples
        ),
        ("aime_hist", "1988-9"): next(n for n in range(1, 1001) if pow(n, 3, 1000) == 888),
        ("aime_hist", "2007-I-1"): sum(n * n % 24 == 0 for n in range(1, isqrt(10**6 - 1) + 1)),
        ("aime_hist", "2021-II-13"): next(
            n for n in range(1, 10000) if (pow(2, n, 1000) + pow(5, n, 1000) - n) % 1000 == 0
        ),
        ("math_train", "intermediate_algebra/1236"): max(prime_factors(int("100111011", 6))),
        ("math_train", "intermediate_algebra/1213"): square_sums[7],
        ("math_train", "number_theory/424"): sum(
            any((n // 7**j) % 7 in (4, 5) for j in range(4)) for n in range(1, 344)
        ),
        ("math_train", "algebra/493"): (2 * 4) * (2 * 3) // 2,  # diagonals of the rhombus
        ("math_train", "number_theory/9"): next(n for n in range(1, 100) if digits_sum(2**n) > 10),
        ("dapo", "3d0f4582-870d-40ef-963e-3f655211542f"): sum(gcd(n, 420) for n in range(1, 421)),
        ("dapo", "86a981e2-1520-4681-9239-d4c707ace66e"): sum(i * (i + 1) * (i + 2) for i in range(1, 2017)) % 2018,
        ("dapo", "c30180a2-65a4-4658-a5b7-2f94208d4377"): sum(map(digits_sum, range(1, 100))),
        ("dapo", "14c85b11-86c9-47e7-8e81-c261a393026a"): sum("0" not in f"{n}{1000 - n}" for n in range(1, 1000)),
        ("dapo", "af48aa57-ed0d-463a-88d0-957eaf62dcbb"): pow(374, 2022, 1000),
        ("deepmath", "21272"): 0,  # 0 < integrand <= 1/2 bounds the expression by 1/(2x).
        ("deepmath", "21871"): sum((n - 3) ** 2 + 4**2 < 6**2 for n in range(-3, 10)),  # sine zeros are real integers.
        ("deepmath", "27681"): factorial(100) % (97**2),
        ("deepmath", "68309"): pow(142, 381, 773),
        ("deepscaler", "86"): 5,  # positive x*(x+2y) divides both sides, leaving 5=x.
        ("deepscaler", "486"): sum(len({n % d for d in (5, 6, 7)}) == 3 for n in range(1, 421)),
        ("deepscaler", "108"): sum(
            n % 2 == 0 and n // 10 != n % 10 for n in range(10, 45) if n // 10 < 5 and n % 10 < 5
        ),
        ("deepscaler", "249"): sum(range(1, 50)),
    }
