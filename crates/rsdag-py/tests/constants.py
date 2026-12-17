"""Bounds of the Python tests, each with its derivation.

LIBM: Difference between rsdag and numpy for an expression with elementary
functions, relative to 1 + |value|. numpy's float64 functions are within
4 ulp (the bound Intel states for SVML, which numpy uses), rsdag's within
1 ulp (exp 0.51 and ln 0.63 ulp, rsdag::constants::exp_ln), and each rounded
operation adds 0.5 ulp. At the points of the tests the error count of both
sides times the condition of the expression is at most 30 ulp: two numpy
functions and four operations without cancellation (14 ulp), or one function
and four operations at the condition 4.8 of the tanh gradient (29 ulp).

ROUND_OFF: Difference between two evaluations of an arithmetic expression of
at most four rounded operations each, in a different order or with fused
multiply-adds, relative to 1 + |value|. At the points of the tests the
condition is at most 2, so the evaluations differ by 2 * 4 * 2 u = 8 eps.

SUM_ORDER: Difference of two sums of the same three terms in different
orders, relative to 1 + |sum|. To first order the orders differ by
2 gamma_2 sum |t| = 4 u sum |t|, and at the points of the test
sum |t| <= 1.35 (1 + |sum|), so the bound is 5.4 u < 3 eps.

FINITE_DIFFERENCE: Error of a central difference with h = 1e-6 of the Lorenz
right-hand side at x = (1, 2, 3), relative to 1 + |J|. The function is
quadratic, so the truncation error is zero. Each component takes at most
three operations on terms of magnitude below 30, so an evaluation is within
3 u 30 = 1e-14, which the division by 2h turns into 1e-8. The roundings of
x + h and x - h move the step by at most ulp(4) / 2h = 4.4e-10 of itself.
The bound is 2e-8.

EXTERN_DIFFERENCE: Error of the central difference of an extern function
without a Jacobian, with h = (3 eps)^(1/3) = 8.7e-6 at arguments within
[-1, 1] (FINITE_DIFFERENCE_STEP of rsdag-py). The test function
(sin(a) b, exp(a - b)) and its third derivatives are at most e^2 = 7.39 in
magnitude there, and Python evaluates each value within 2 eps |f|. The
truncation is at most h^2 7.39 / 6 = 9.4e-11, and the rounding of the two
values over 2h is at most 2 (2 eps 7.39) / 2h = 3.8e-10. The bound is 5e-10.

EXTERN_RELATIVE_DIFFERENCE: Error of the central difference of the extern
function a * a at |a| from 1e4 to 1e7, relative to the derivative 2 |a|.
The step is h = c |a| with c = (3 eps)^(1/3) = 8.7e-6, and the truncation
is zero because the function is quadratic. Each value is one rounded
product within u (1 + c)^2 a^2, the realized step and the difference of the
two values are exact by Sterbenz's lemma, and the division adds u. The
error is at most u (1 + c)^2 / (2 c) + u = 6.4e-12 of 2 |a|. The bound is
1e-11.

NEWTON_ROOT: Distance of the Newton iterate from the root (sqrt 2, sqrt 2)
of x^2 + y^2 - 4 and x - y once the step stops shrinking. The residual is
evaluated within 3 roundings of terms below 4, 6 u 4 = 2.7e-15, and the
inverse of the Jacobian at the root has the norm 0.68, so the iterate is
within 1.8e-15 of the root, plus half an ulp of sqrt 2. The bound is
10 eps = 2.2e-15.

LINEAR_ALGEBRA: Error of a matrix product against numpy, relative to
1 + |value|. The product of A (8 x 6) and B (6 x 3) in two orders differs by
2 gamma_6 |A| |B|, at most 1.2e-14 (1 + |AB|) for the matrices of the test.
The product of the 10 x 10 matrix A with the vector x of the test, whose
entries are all positive, differs by 2 gamma_10 |A x| = 2.2e-15 |A x|. The
bound is 1.2e-14.
"""

import numpy as np

EPS = np.finfo(float).eps

LIBM = 32 * EPS

ROUND_OFF = 8 * EPS

SUM_ORDER = 3 * EPS

FINITE_DIFFERENCE = 2e-8

LINEAR_ALGEBRA = 1.2e-14

EXTERN_DIFFERENCE = 5e-10

EXTERN_RELATIVE_DIFFERENCE = 1e-11

NEWTON_ROOT = 10 * EPS
