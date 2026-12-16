"""Five autonomous models with 32 states each. State is the leading axis."""
import numpy as np

N = 32
BATCHES = (1, 512)
ROTATION = 32
ROUNDS = 30
BUILDS = 4
PAIRS = ("RSDAG Tape", "CasADi SX", "RSDAG Native", "CasADi C")
CIRCUITS = ("Chain", "Tree")


def parents(n, tree):
    edges = np.arange(n - 1)
    return edges // 2 if tree else edges


def diodes(x, xp, tree):
    n = x.shape[0]
    parent = parents(n, tree)
    d = 1e-12 * (xp.exp(40 * (x[parent] - x[1:])) - 1)
    zero = 0 * x[:1]
    incoming = xp.vertcat(zero, d)
    if tree:
        pairs = xp.vertcat(d, zero)
        outgoing = xp.vertcat(pairs[::2] + pairs[1::2], 0 * x[n//2:])
    else:
        outgoing = xp.vertcat(d, zero)
    return 1e-3 * x + outgoing - incoming


def springs(x, xp):
    """Unit masses with viscous damping and cubic springs on a ring."""
    n = x.shape[0] // 2
    q, v = x[:n], x[n:]
    right = (np.arange(n) + 1) % n
    stretch = q[right] - q
    force = stretch + stretch**3
    return xp.vertcat(v, force - force[(np.arange(n) - 1) % n] - 0.1 * v)


def brusselator(x, xp):
    """Two species per site on a periodic square grid with unit spacing."""
    n = x.shape[0] // 2
    side = int(np.sqrt(n))
    grid = np.arange(n).reshape(side, side)

    def laplace(u):
        neighbors = [u[np.roll(grid, d, axis).ravel()] for axis in (0, 1) for d in (-1, 1)]
        return sum(neighbors) - 4 * u

    u, v = x[:n], x[n:]
    reaction = u**2 * v - 3 * u
    return xp.vertcat(1 - u + reaction + 0.1 * laplace(u), -reaction + 0.2 * laplace(v))


def kuramoto(x, xp):
    """Globally coupled phases with natural frequencies spaced by 1/n."""
    n = x.shape[0]
    s, c = xp.sin(x), xp.cos(x)
    mean_field = c * xp.sum1(s) - s * xp.sum1(c)
    frequencies = np.arange(n).reshape((n,) + (1,) * (len(x.shape) - 1))
    return (xp.array(frequencies) + mean_field) / n


MODELS = {
    "Chain": (lambda x, xp: diodes(x, xp, False), -0.3, 0.3),
    "Tree": (lambda x, xp: diodes(x, xp, True), -0.3, 0.3),
    "Springs": (springs, -1., 1.),
    "Brusselator": (brusselator, 0., 4.),
    "Kuramoto": (kuramoto, -np.pi, np.pi),
}
