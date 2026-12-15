from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Parameters:
    a1: float = 0.2
    a2: float = 0.3
    a3: float = 0.1
    b1: float = 1.0
    b2: float = 1.0
    c1: float = 1.0
    c2: float = 0.5
    c3: float = 1.0
    c4: float = 1.0
    d1: float = 0.2
    d2: float = 1.0
    r1: float = 1.5
    r2: float = 1.0
    s: float = 0.33
    alpha: float = 0.3  # this alpha is part of the model, not the learning rate
    rho: float = 0.01


PARAMETERS = Parameters()
# the 20 doses as a fraction of the max dose 10, so 0 to 10 mg/L/day
STANDARD_ACTIONS = np.array([
    0, .01, .02, .03, .04, .06, .08, .1, .15, .2,
    .25, .3, .35, .4, .5, .6, .7, .8, .9, 1.,
])
LOW_STAGE_ACTIONS = np.array([
    .5, .55, .6, .65, .7, .75, .78, .8, .82, .85,
    .87, .9, .91, .92, .93, .94, .95, .97, .98, 1.,
])
# the edges of the 20 D bins for case 3, the last bin has no upper edge.
# searchsorted with side='left' keeps the bins right closed like the paper
CASE3_EDGES = np.array([
    .03, .1, .2, .3, .4, .5, .6, .7, .8, .9,
    1., 1.2, 1.4, 1.6, 1.8, 2., 2.2, 2.5, 3.,
])


def rhs(t, state, infusion, p=PARAMETERS):
    # the 4 equations: dN/dt, dT/dt, dI/dt, dC/dt. the dose only goes into the drug equation
    N, T, I, C = state
    return np.array([
        p.r2*N*(1-p.b2*N) - p.c4*N*T - p.a3*N*C,
        p.r1*T*(1-p.b1*T) - p.c2*I*T - p.c3*T*N - p.a2*T*C,
        p.s + p.rho*I*T/(p.alpha+T) - p.c1*I*T - p.d1*I - p.a1*I*C,
        -p.d2*C + infusion,
    ], dtype=float)


def error_measure(state, case='case3', beta=.9):
    N, T, _, _ = state
    # deviation D = beta*T + (1-beta)*(1-N), beta 0.9 so tumor counts 9 times more than losing normal cells
    value = beta*T + (1-beta)*(1-N) if case == 'case3' else T
    if value < -1e-12:
        raise ValueError('Negative error: these states/parameters are outside this reward setup.')
    return float(max(value, 0.0))


def improvement_reward(before, after):
    # paper reward (eq 10), the fraction D dropped. 0 if it didnt drop or D is already 0
    if not np.isfinite([before, after]).all() or min(before, after) < 0:
        raise ValueError('Errors must be finite and nonnegative.')
    return float((before-after)/before) if before > 0 and after < before else 0.0
