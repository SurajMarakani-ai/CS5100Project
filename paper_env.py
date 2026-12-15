import gymnasium as gym
import numpy as np
from scipy.integrate import solve_ivp
from paper_model import (PARAMETERS, STANDARD_ACTIONS, LOW_STAGE_ACTIONS,
                         rhs, error_measure, improvement_reward)


class PaperChemoEnv(gym.Env):
    def __init__(self, case='case3', observation_mode='paper', *,
                 initial_state=(.6, .6, 1., 0.), dt=.25, max_steps=600,
                 stop_on_goal=True, parameters=PARAMETERS,
                 rtol=1e-8, atol=1e-10, solver_max_step=np.inf, dose_cost=0.0):
        if case not in ('case1', 'case3', 'case2_low', 'case2_high'):
            raise ValueError('Unknown case.')
        if observation_mode not in ('paper', 'full'):
            raise ValueError('Choose paper or full observations.')
        if not np.isfinite(dt) or dt <= 0 or int(max_steps) != max_steps or max_steps < 1:
            raise ValueError('Use a positive dt and integer max_steps.')
        self.case, self.observation_mode = case, observation_mode
        self.p, self.initial_state = parameters, np.array(initial_state, dtype=float)
        self.dt, self.max_steps, self.stop_on_goal = dt, int(max_steps), stop_on_goal
        self.rtol, self.atol, self.solver_max_step = rtol, atol, solver_max_step
        # drug cost in the reward. 0 = the paper's reward (eq 10).
        # with a cost, every step pays dose_cost * (dose / u_max), so the max dose costs dose_cost
        # per step. this is what stops the actor critic from sitting at a high dose forever,
        # under the paper reward that stuck state just gives 0 reward so nothing pushes it out
        self.dose_cost = float(dose_cost)
        self.action_fractions = (LOW_STAGE_ACTIONS if case == 'case2_low' else STANDARD_ACTIONS).copy()
        self.u_max = .5 if case == 'case2_low' else 10.
        self.goal_error = .03 if case == 'case3' else (.2 if case == 'case2_low' else .0063)
        self.action_space = gym.spaces.Discrete(len(self.action_fractions))
        self.observation_space = gym.spaces.Box(0., np.inf, shape=(1 if observation_mode == 'paper' else 4,), dtype=np.float64)
        self._finished = True

    def _observation(self):
        return (np.array([error_measure(self.state, self.case)])
                if self.observation_mode == 'paper' else self.state.copy())

    def _at_goal(self, error):
        if self.case == 'case2_low':
            return .1 < error <= .2  # table 2 in the paper, state 7
        return error <= self.goal_error

    def _info(self):
        e = error_measure(self.state, self.case)
        return dict(state=self.state.copy(), time=self.time, error=e,
                    goal_reached=self._at_goal(e), case=self.case,
                    observation_mode=self.observation_mode)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        self.state = np.array((options or {}).get('initial_state', self.initial_state), dtype=float)
        if self.state.shape != (4,) or not np.isfinite(self.state).all() or (self.state < 0).any():
            raise ValueError('Initial state must contain four finite nonnegative numbers.')
        e = error_measure(self.state, self.case)
        if self.stop_on_goal and self._at_goal(e):
            raise ValueError('Initial state already satisfies the training goal; use stop_on_goal=False for analysis.')
        self.time, self.steps, self._finished = 0., 0, False
        return self._observation(), self._info()

    def step(self, action):
        if self._finished:
            raise RuntimeError('Call reset before stepping a new episode.')
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not self.action_space.contains(action):
            raise ValueError('Pass an integer action index from 0 to 19, not a dose.')
        # action is an index 0 to 19, turn it into the dose in mg/L/day
        dose = float(self.u_max*self.action_fractions[action])
        # deviation D before the step (D_t)
        e_before = error_measure(self.state, self.case)
        t_end = (self.steps+1)*self.dt
        # solve the 4 equations (N, T, I, C) for 0.25 days (6 hours) with the dose held the same the whole time
        sol = solve_ivp(rhs, (self.time, t_end), self.state,
                        args=(dose, self.p), method='RK45', rtol=self.rtol,
                        atol=self.atol, max_step=self.solver_max_step)
        candidate = sol.y[:, -1]
        if not sol.success or not np.isfinite(candidate).all():
            raise RuntimeError(f'ODE integration failed: {sol.message}')
        if candidate.min() < -1e-8:
            raise FloatingPointError('Materially negative population: inspect solver tolerances.')
        self.state = np.maximum(candidate, 0.)  # only numerical roundoff is clipped
        self.time, self.steps = t_end, self.steps+1
        # deviation D after the step (D_t+1)
        e_after = error_measure(self.state, self.case)
        # paper reward (eq 10): how much D dropped as a fraction, (D_t - D_t+1)/D_t, and 0 if it didnt drop
        paper_reward = improvement_reward(e_before, e_after)
        # my reward: paper reward minus the drug cost, dose/10 so the max dose pays the full dose_cost
        reward = paper_reward - self.dose_cost * dose / self.u_max
        # episode ends when D <= 0.03 (the goal) or after 600 steps (150 days)
        terminated = bool(self.stop_on_goal and self._at_goal(e_after))
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._finished = terminated or truncated
        info = self._info()
        info.update(dose=dose, dose_fraction=float(self.action_fractions[action]),
                    error_before=e_before, solver_nfev=sol.nfev,
                    paper_reward=paper_reward)  # reward without the drug cost
        return self._observation(), reward, terminated, truncated, info


