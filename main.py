import os
import sys
import csv
import re
import json
import time
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # no plot windows, every figure is saved to a file
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy.integrate import trapezoid

from agents import QLearningAgent, ActorCriticAgent
from nn import get_nn
from paper_env import PaperChemoEnv
from paper_model import PARAMETERS, CASE3_EDGES, STANDARD_ACTIONS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
# how many runs go at the same time, each one uses one cpu core (uses less on a laptop with fewer cores)
PARALLEL_RUNS = min(8, os.cpu_count() or 1)
# how often the progress bars show up in the terminal, in seconds
PROGRESS_EVERY = 30


# discount for both agents, 0.7 same as the paper so rewards far in the future dont count much
GAMMA = 0.7
# q learning explores 10% of the time in training, in testing its 0 so it just takes the best action
EPSILON = 0.1
# q learning step size. its hard coded to 0.5 inside learn() in agents.py so this is just to save it
# (the paper used 0.2 and halved it every 500 scenarios, I didnt tune this)
Q_ALPHA = 0.5
# how many time steps each agent trains for on every seed, q learning gets the same so its fair
TRAINING_STEPS = 20000
# an episode gets cut off at 600 steps, 600 x 0.25 days = 150 simulated days
MAX_EPISODE_STEPS = 600
# the one patient (N, T, I, C) used for all the trajectory graphs
FIXED_START = [.6, .6, 1., 0.]

# experiments 1 to 3 pick settings using these training seeds and starting patients
# every seed gets tested on the same 30 random patients
VALIDATION_SEEDS = [0, 1, 2]
VALIDATION_CASES = 30
VALIDATION_CASE_SEED = 20000
# the final comparison uses different seeds and different patients so the test is fresh
# none of these were used to pick any settings
FINAL_SEEDS = [10, 11, 12, 13, 14]
FINAL_CASES = 100
FINAL_CASE_SEED = 40000

# 20 doses from 0 to 10 mg/L/day, same as the paper
N_ACTIONS = len(STANDARD_ACTIONS)
# 20 bins of the deviation D for q learning
N_STATES = len(CASE3_EDGES) + 1


# =====================================================================================
# what each agent sees (the 4 state implementation)
# =====================================================================================
# q learning sees the bin of the deviation D ("paper" mode of the simulator).
# the actor critic sees the 4 simulator states (N, T, I, C) ("full" mode). N and T are in [0, 1],
# I stays below about 1.7 and C can get close to the max dose 10, so C is divided by 10.
FULL_STATE_SCALE = np.array([1.0, 1.0, 1.0, 10.0], dtype=np.float32)


def obs_mode(algorithm):
    return "paper" if algorithm == "q" else "full"


def prepare_state(observation, algorithm):
    if algorithm == "q":
        return int(np.searchsorted(CASE3_EDGES, observation[0], side="left"))   # bin index of D
    return np.asarray(observation, dtype=np.float32) / FULL_STATE_SCALE        # (N, T, I, C/10)


def sample_start(rng):
    # a random patient: N ~ U(0.45, 0.8), T ~ U(0.3, 0.8), I ~ U(0.3, 1.3), C = 0
    return [rng.uniform(.45, .80), rng.uniform(.30, .80), rng.uniform(.30, 1.30), 0.0]


def make_agent(algorithm, architecture, learning_rate, seed):
    # clear tensorflow and set the seed so the same seed always trains the same agent
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    if algorithm == "q":
        # q learning agent from agents.py, a 20 bins x 20 doses table that starts at all 0
        return QLearningAgent(seed=seed, gamma=GAMMA, learning_rate=Q_ALPHA, epsilon=EPSILON)
    # actor critic agent from agents.py, alpha here is the adam learning rate
    agent = ActorCriticAgent(alpha=learning_rate, gamma=GAMMA, n_actions=N_ACTIONS)
    # swap in the network with the hidden layers for this run, keep the fresh adam optimizer
    # (get_nn in nn.py makes one hidden layer for each number in the list)
    optimizer = agent.actor_critic.optimizer
    agent.actor_critic = get_nn(N_ACTIONS, hidden_dims=architecture)
    agent.actor_critic.compile(optimizer=optimizer)
    # call it once on 4 zeros so the weights get built for the 4 inputs N, T, I, C
    agent.actor_critic(np.zeros((1, 4), dtype=np.float32))
    return agent

#Training the agent here
def record(info, reward=0.0):
    # day, normal, tumor, immune, drug concentration, infusion, deviation D, reward
    return [info["time"], *info["state"], info.get("dose", 0.0), info["error"], reward]


def train(agent, algorithm, seed, dose_cost):
    starts = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    action_rng = np.random.default_rng(seed)
    env = PaperChemoEnv(case="case3", max_steps=MAX_EPISODE_STEPS,
                        observation_mode=obs_mode(algorithm), dose_cost=dose_cost)
    observation, info = env.reset(options={"initial_state": sample_start(starts)})
    history = []
    total_reward, episode = 0.0, 1
    discounted_total, discount = 0.0, 1.0
    try:
        for step in range(1, TRAINING_STEPS + 1):
            # turn what the simulator gives back into the state each agent sees (bin or N, T, I, C)
            state = prepare_state(observation, algorithm)
            if algorithm == "q":
                # q learning picks with e greedy, random dose with probability epsilon otherwise the best q value
                action = agent.choose_action(state, operation="train", eps=agent.epsilon, random=action_rng)
            else:
                # actor critic samples a dose from the actor's softmax probabilities so it explores on its own
                action = agent.choose_action(state)
            # simulate 0.25 days with that dose, the simulator gives back the next state and the reward
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = prepare_state(next_obs, algorithm)
            # the 150 day time limit still bootstraps, only reaching the goal ends future reward
            if algorithm == "q":
                # update the q table with the TD error
                agent.learn(state, action, reward, next_state, terminated, episode)
            else:
                # critic learns V(s) and the actor uses the TD error to push the dose it took up or down
                agent.learn(state, reward, next_state, terminated)
            observation = next_obs
            total_reward += reward
            discounted_total += discount * reward
            discount *= GAMMA
            if terminated or truncated:
                history.append((step, total_reward, discounted_total))
                if episode == 1 or episode % 10 == 0:
                    print(f"  Episode {episode}: reward={total_reward:.3f}, steps={step}", flush=True)
                episode += 1
                total_reward = 0.0
                discounted_total, discount = 0.0, 1.0
                observation, info = env.reset(options={"initial_state": sample_start(starts)})
    finally:
        env.close()
    return history

#test on agent after learning
def evaluate(agent, algorithm, initial, rng, dose_cost):
    # learning off: q learning is greedy (e = 0), the actor critic takes its most likely dose.
    # after the goal D <= 0.03 is reached the dose is set to 0.
    env = PaperChemoEnv(case="case3", max_steps=MAX_EPISODE_STEPS, stop_on_goal=False,
                        observation_mode=obs_mode(algorithm), dose_cost=dose_cost)
    observation, info = env.reset(options={"initial_state": initial})
    trace, reached = [record(info)], bool(info["goal_reached"])
    # return R = sum gamma^k r, from the first step up to the step that first reaches the goal
    discounted_return, discount = 0.0, 1.0
    goal_day = 0.0 if reached else float("nan")
    if algorithm == "q":
        old_epsilon, agent.epsilon = agent.epsilon, 0.0
    try:
        for step in range(MAX_EPISODE_STEPS):
            state = prepare_state(observation, algorithm)
            if reached:
                # goal reached so stop giving drug
                action = 0
            elif algorithm == "q":
                # q learning just takes the best q value, no exploring in testing
                action = agent.choose_action(state, operation="evaluate", eps=0.0, random=rng)
            else:
                # actor critic takes the dose with the highest probability, ties get picked randomly
                _, probabilities = agent.actor_critic(np.asarray([state], dtype=np.float32))
                probabilities = probabilities.numpy()[0]
                best = np.flatnonzero(probabilities == probabilities.max())
                action = int(rng.choice(best))
            observation, reward, terminated, truncated, info = env.step(action)
            trace.append(record(info, reward))
            if not reached:
                discounted_return += discount * reward
                discount *= GAMMA
                if info["goal_reached"]:
                    goal_day = info["time"]
            reached = reached or info["goal_reached"]
            if terminated or truncated:
                break
    finally:
        env.close()
        if algorithm == "q":
            agent.epsilon = old_epsilon
    data = np.asarray(trace)
    days = data[:, 0]
    metrics = dict(error=trapezoid(data[:, 6], days) / days[-1],     # mean D over the 150 days
                   success=float(reached),                             # goal D <= 0.03 reached
                   min_normal=data[:, 1].min(),                        # lowest normal cells N
                   normal_deficit=trapezoid(np.maximum(0, 1 - data[:, 1]), days) / days[-1],
                   dose=np.dot(data[1:, 5], np.diff(days)),            # total drug (mg/L)
                   final_tumor=float(data[-1, 2]),
                   discounted_return=float(discounted_return),         # return R
                   goal_day=float(goal_day))
    return trace, metrics


def mean_ignoring_nan(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def save_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def paired_analysis(case_rows, results, output_dir, bootstrap_reps=2000):
    """AC - Q on the same seeds and patients, with a 95% paired bootstrap interval."""
    metric_names = ("error", "success", "min_normal", "final_tumor", "dose", "discounted_return")
    keys = {(row["algorithm"], row["seed"], row["case"]): row for row in case_rows}
    all_cases = sorted({row["case"] for row in case_rows})
    seeds = [seed for seed in sorted({row["seed"] for row in results})
             if all((a, seed, case) in keys for a in ("q", "ac") for case in all_cases)]
    if not seeds:
        return
    summary_rows = []
    rng = np.random.default_rng(91731)
    for metric in metric_names:
        q_values = np.array([[keys[("q", s, c)][metric] for c in all_cases] for s in seeds], dtype=float)
        ac_values = np.array([[keys[("ac", s, c)][metric] for c in all_cases] for s in seeds], dtype=float)
        differences = ac_values - q_values
        # resample seeds and patients, keeping each q / ac pair together
        boot_means = np.empty(bootstrap_reps, dtype=float)
        for b in range(bootstrap_reps):
            seed_sample = rng.integers(0, len(seeds), size=len(seeds))
            case_sample = rng.integers(0, len(all_cases), size=len(all_cases))
            boot_means[b] = differences[np.ix_(seed_sample, case_sample)].mean()
        low, high = np.quantile(boot_means, [.025, .975])
        summary_rows.append(dict(metric=metric, q_mean=float(q_values.mean()),
                                 actor_critic_mean=float(ac_values.mean()),
                                 ac_minus_q_mean=float(differences.mean()),
                                 bootstrap_95_low=float(low), bootstrap_95_high=float(high),
                                 training_seeds=len(seeds), evaluation_cases=len(all_cases),
                                 bootstrap_replicates=bootstrap_reps))
    save_csv(output_dir / "paired_comparison_summary.csv", summary_rows)


def run_experiment(run):
    """one run = one folder in results/: train every algorithm on every seed, then test it."""
    output_dir = Path(run["folder"])
    output_dir.mkdir(parents=True, exist_ok=False)
    case_seed, action_seed = np.random.SeedSequence(run["case_seed"]).spawn(2)
    case_rng = np.random.default_rng(case_seed)
    cases = [sample_start(case_rng) for _ in range(run["cases"])]
    case_rows, results, training_rows, trajectory_rows = [], [], [], []

    for algorithm in run["algorithms"]:
        for seed in run["seeds"]:
            print(f"\n{algorithm} | seed={seed}", flush=True)
            agent = make_agent(algorithm, run["architecture"], run["rate"], seed)
            history = train(agent, algorithm, seed, run["cost"])
            frozen = [agent.table.copy()] if algorithm == "q" else agent.actor_critic.get_weights()
            nominal, _ = evaluate(agent, algorithm, FIXED_START,
                                  np.random.default_rng(run["case_seed"]), run["cost"])
            rng = np.random.default_rng(action_seed)
            scores = []
            print(f"  testing on {len(cases)} patients", flush=True)
            for number, initial in enumerate(cases, start=1):
                _, metrics = evaluate(agent, algorithm, initial, rng, run["cost"])
                scores.append(metrics)
                if number % 5 == 0 or number == len(cases):
                    print(f"  tested {number}/{len(cases)} patients", flush=True)
                case_rows.append(dict(algorithm=algorithm, seed=seed, case=number, **metrics))
            # testing must not change what the agent learned
            after = [agent.table] if algorithm == "q" else agent.actor_critic.get_weights()
            for before, current in zip(frozen, after):
                np.testing.assert_array_equal(before, current, err_msg="Evaluation changed the learner.")
            result = {key: mean_ignoring_nan([row[key] for row in scores]) for key in scores[0]}
            results.append(dict(algorithm=algorithm, seed=seed, **result))
            training_rows += [dict(algorithm=algorithm, seed=seed, step=step,
                                   episode_reward_undiscounted=total, episode_discounted_return=disc)
                              for step, total, disc in history]
            trajectory_rows += [dict(algorithm=algorithm, seed=seed, day=r[0], normal=r[1], tumor=r[2],
                                     immune=r[3], drug_concentration=r[4], infusion=r[5],
                                     error=r[6], reward=r[7]) for r in nominal]
            print(f"  mean D={result['error']:.6f}, goals={result['success']:.0%}, "
                  f"min N={result['min_normal']:.4f}, drug={result['dose']:.3f}", flush=True)

    save_csv(output_dir / "case_metrics.csv", case_rows)
    save_csv(output_dir / "training_seed_summary.csv", results)
    save_csv(output_dir / "training_history.csv", training_rows)
    save_csv(output_dir / "fixed_start_trajectories.csv", trajectory_rows)
    if set(run["algorithms"]) == {"q", "ac"}:
        paired_analysis(case_rows, results, output_dir)
    # written last: a folder with run_settings.json is a finished run
    (output_dir / "run_settings.json").write_text(json.dumps({
        "algorithms": run["algorithms"], "architecture": run["architecture"],
        "actor_critic_learning_rate": run["rate"], "q_learning_alpha": Q_ALPHA,
        "dose_cost": run["cost"], "training_seeds": run["seeds"], "training_steps": TRAINING_STEPS,
        "evaluation_cases": run["cases"], "case_seed": run["case_seed"], "gamma": GAMMA,
        "epsilon": EPSILON, "post_goal_infusion": 0,
        "reward": "(D_t - D_t+1)/D_t if D drops else 0, minus dose_cost * dose / 10",
        "observation": {"q": "index of 20 D bins", "ac": "(N, T, I, C/10)"}}, indent=2) + "\n")



# =====================================================================================
# REPORT EXPERIMENTS  (all of them use the actor critic with the 4 inputs N, T, I, C)
# q learning and agents.py / nn.py are not changed for any of these
# each experiment uses the best setting from the one before it
# =====================================================================================
# starting actor critic settings (same as the dec 11 four input run that worked)
BASE_ARCHITECTURE = [64, 64]
BASE_RATE = 0.001

# -------- Experiment 1: reward --------
# the paper reward gives 0 when D doesnt drop, so a policy stuck at a high dose loses nothing
# and the actor critic often collapses to always giving 9 or 10. here a drug cost is added
# (0 = paper reward). q learning and the actor critic both get the same reward
EXP1_DOSE_COSTS = [0.0, 0.01, 0.03, 0.1]
# -------- Experiment 2: learning rate --------
# same reward and 64-64 network, change only the adam learning rate of the actor critic
EXP2_RATES = [0.0001, 0.0003, 0.001, 0.003]
# -------- Experiment 3: architecture --------
# uses the best learning rate from experiment 2 and changes the hidden layers
EXP3_ARCHITECTURES = [[32, 32], [64, 64], [64, 64, 32], [1024, 512]]
# network for the final test. the rule picked 32-32 but it tied with 64-64
# (both 90/90 on validation, D 0.0106 vs 0.0107) and 64-64 learned faster in training
# (4,038 vs 5,277 steps, figures/Figure5_data_architecture.csv), so the final uses 64-64.
# the 32-32 final is still run so it can be reported
FINAL_ARCHITECTURE = [64, 64]


def make_run(folder, algorithms, architecture, rate, cost, validation):
    seeds, cases, case_seed = ((VALIDATION_SEEDS, VALIDATION_CASES, VALIDATION_CASE_SEED) if validation
                               else (FINAL_SEEDS, FINAL_CASES, FINAL_CASE_SEED))
    return {"folder": str(RESULTS / folder), "algorithms": algorithms, "architecture": architecture,
            "rate": rate, "cost": cost, "seeds": seeds, "cases": cases, "case_seed": case_seed}


def experiment_1():
    # one run per drug cost, both q learning and actor critic
    return [make_run(f"exp1_reward/cost_{c:g}", ["q", "ac"], BASE_ARCHITECTURE, BASE_RATE, c, True)
            for c in EXP1_DOSE_COSTS]


def experiment_2(cost):
    # one run per learning rate, actor critic only, with the cost picked in experiment 1
    return [make_run(f"exp2_learning_rate/lr_{r:g}", ["ac"], BASE_ARCHITECTURE, r, cost, True)
            for r in EXP2_RATES]


def experiment_3(cost, rate):
    # one run per network, actor critic only, with the cost and learning rate picked before
    return [make_run(f"exp3_architecture/arch_{arch_name(a)}", ["ac"], a, rate, cost, True)
            for a in EXP3_ARCHITECTURES]


# -------- Final comparison: q learning vs actor critic --------
# best reward, learning rate and architecture, on the fresh seeds and patients
def final_runs(cost, rate, picked_architecture):
    runs = [make_run(f"final/q_vs_ac_{arch_name(FINAL_ARCHITECTURE)}_cost_{cost:g}", ["q", "ac"],
                     FINAL_ARCHITECTURE, rate, cost, False)]
    # the two extra final runs that sentences in the paper refer to
    if picked_architecture != FINAL_ARCHITECTURE:
        runs.append(make_run(f"final/q_vs_ac_{arch_name(picked_architecture)}_cost_{cost:g}", ["q", "ac"],
                             picked_architecture, rate, cost, False))
    runs.append(make_run(f"final/q_vs_ac_{arch_name(FINAL_ARCHITECTURE)}_cost_0", ["q", "ac"],
                         FINAL_ARCHITECTURE, rate, 0.0, False))   # the paper's reward, no drug cost
    return runs


def arch_name(architecture):
    return "-".join(str(size) for size in architecture)


def pick_best(runs, name):
    """the rule fixed before the final test: highest actor critic goal rate on the validation
    patients, then lowest mean D."""
    best, best_score = None, None
    for run in runs:
        rows = [r for r in read(Path(run["folder"]) / "training_seed_summary.csv") if r["algorithm"] == "ac"]
        score = (np.mean([r["success"] for r in rows]), -np.mean([r["error"] for r in rows]))
        if best_score is None or score > best_score:
            best, best_score = run, score
    (RESULTS / f"selection_{name}.json").write_text(json.dumps({
        "rule": "highest validation goal rate of the actor critic, then lowest mean D",
        "selected": Path(best["folder"]).name, "goal_rate": float(best_score[0]),
        "mean_D": float(-best_score[1]), "architecture": best["architecture"],
        "learning_rate": best["rate"], "dose_cost": best["cost"]}, indent=2) + "\n")
    print(f"best from {name}: {Path(best['folder']).name}", flush=True)
    return best


def run_one(run):
    # one thread and deterministic ops, so a rerun gives exactly the same numbers
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    from contextlib import redirect_stdout, redirect_stderr
    log_path = f"{run['folder']}.log"
    with open(log_path, "w") as log, redirect_stdout(log), redirect_stderr(log):
        run_experiment(run)
    shutil.move(log_path, Path(run["folder"]) / "log.txt")
    print(f"finished {Path(run['folder']).relative_to(HERE)}", flush=True)


def run_all(runs):
    """runs the runs that are not finished yet, a few at a time. finished ones are skipped."""
    import multiprocessing
    to_do = []
    for run in runs:
        folder = Path(run["folder"])
        if (folder / "run_settings.json").exists():
            print(f"already done, skipping {folder.relative_to(HERE)}")
            continue
        if folder.exists():
            shutil.rmtree(folder)      # stopped halfway last time, start it over
        folder.parent.mkdir(parents=True, exist_ok=True)
        print(f"starting {folder.relative_to(HERE)}  (progress in {folder.name}.log)", flush=True)
        to_do.append(run)
    if to_do:
        started = time.time()
        with multiprocessing.get_context("spawn").Pool(PARALLEL_RUNS, maxtasksperchild=1) as pool:
            job = pool.map_async(run_one, to_do, chunksize=1)
            while not job.wait(PROGRESS_EVERY) and not job.ready():
                show_progress(to_do, started)
            job.get()   # stops here with the error if a run crashed


def run_progress(run):
    """how far one run is (0 to 1) and what it is doing, read from its log file."""
    folder = Path(run["folder"])
    if (folder / "run_settings.json").exists():
        return 1.0, "done"
    log = Path(f"{folder}.log")
    if not log.exists():
        return 0.0, "waiting for a free cpu core"
    lines = log.read_text(errors="ignore").splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"(q|ac) \| seed=\d+$", line)]
    if not starts:
        return 0.0, "starting"
    total = len(run["algorithms"]) * len(run["seeds"])
    finished = sum(line.startswith("  mean D=") for line in lines)
    current = lines[starts[-1]:]
    # rough share of the time spent training vs testing one seed
    train_share = TRAINING_STEPS / (TRAINING_STEPS + run["cases"] * MAX_EPISODE_STEPS / 2)
    tested = [re.search(r"tested (\d+)/(\d+)", line) for line in current]
    tested = [m for m in tested if m]
    steps = [re.search(r"steps=(\d+)", line) for line in current]
    steps = [int(m.group(1)) for m in steps if m]
    if finished == len(starts):
        part, doing = 0.0, "saving"
    elif tested:
        done, out_of = int(tested[-1].group(1)), int(tested[-1].group(2))
        part, doing = train_share + (1 - train_share) * done / out_of, f"testing patient {done}/{out_of}"
    elif any(line.startswith("  testing on") for line in current):
        part, doing = train_share, "testing patients"
    else:
        step = steps[-1] if steps else 0
        part, doing = train_share * step / TRAINING_STEPS, f"training step {step:,}/{TRAINING_STEPS:,}"
    name = "Q-learning" if current[0].startswith("q") else "actor critic"
    return (finished + part) / total, f"{name} seed {current[0].split('=')[1]} ({len(starts)}/{total}): {doing}"


def minutes(seconds):
    hours, mins = divmod(round(seconds / 60), 60)
    return f"{hours} h {mins:02d} min" if hours else f"{mins} min"


def show_progress(runs, started):
    progress = [run_progress(run) for run in runs]
    fractions = [fraction for fraction, _ in progress]
    elapsed = time.time() - started
    slowest = min(fractions)
    left = f", about {minutes(elapsed * (1 - slowest) / slowest)} left" if slowest > 0.03 else ""
    group = Path(runs[0]["folder"]).parent.name
    print(f"\n[{group}] {sum(f >= 1 for f in fractions)}/{len(runs)} runs finished, "
          f"{minutes(elapsed)} elapsed", flush=True)
    for run, (fraction, doing) in zip(runs, progress):
        bar = "#" * round(20 * fraction) + "-" * (20 - round(20 * fraction))
        print(f"  {Path(run['folder']).name:<26} [{bar}] {100 * fraction:3.0f}%  {doing}", flush=True)


def run_everything():
    print("\n=== step 1 of 5: experiment 1, reward (drug cost) ===", flush=True)
    run_all(experiment_1())
    cost = pick_best(experiment_1(), "exp1")["cost"]
    print("\n=== step 2 of 5: experiment 2, learning rate ===", flush=True)
    run_all(experiment_2(cost))
    rate = pick_best(experiment_2(cost), "exp2")["rate"]
    print("\n=== step 3 of 5: experiment 3, network architecture ===", flush=True)
    run_all(experiment_3(cost, rate))
    picked = pick_best(experiment_3(cost, rate), "exp3")["architecture"]
    print("\n=== step 4 of 5: final comparison on new patients ===", flush=True)
    run_all(final_runs(cost, rate, picked))
    (RESULTS / "selection_final.json").write_text(json.dumps({
        "architecture": FINAL_ARCHITECTURE, "learning_rate": rate, "dose_cost": cost,
        "note": "experiment 3 rule picked the network in selection_exp3.json; FINAL_ARCHITECTURE in main.py sets the final one"},
        indent=2) + "\n")


# =====================================================================================
# figures and tables for the paper (all saved in figures/)
# =====================================================================================
Q_COLOR, AC_COLOR = "#257de0", "#f47230"
NAMES = {"q": "Q-learning (D bin)", "ac": "Actor–critic (N, T, I, C)"}
COLORS = {"q": Q_COLOR, "ac": AC_COLOR}
PALETTE = ["#7a4fb5", AC_COLOR, "#00b894", "#f2a600", Q_COLOR]


def read(path):
    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    with open(path, newline="") as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def seed_rows(folder, algorithm):
    return [r for r in read(Path(folder) / "training_seed_summary.csv") if r["algorithm"] == algorithm]


def cases_of(folder):
    return json.loads((Path(folder) / "run_settings.json").read_text())["evaluation_cases"]


def fmt(value, digits):
    """a number as text with a fixed number of decimals, so 0.420 keeps its last 0."""
    return f"{value:.{digits}f}"


def summary(rows, cases):
    """one row of a results table from the per-seed rows."""
    m = lambda key: float(np.nanmean([r[key] for r in rows]))
    return {"reliable_seeds": f"{sum(r['success'] == 1.0 for r in rows)}/{len(rows)}",
            "goal_patients": f"{round(m('success') * cases * len(rows))}/{cases * len(rows)}",
            "mean_D": fmt(m("error"), 4), "min_N": fmt(m("min_normal"), 3),
            "drug_mg_per_L": fmt(m("dose"), 0), "return_R": fmt(m("discounted_return"), 3)}


def save_figure(fig, name, listing, where):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    listing.append((f"{name}.png", where))
    print("figure:", f"figures/{name}.png")


def save_table(name, rows, listing, where):
    save_csv(FIGURES / f"{name}.csv", rows)
    listing.append((f"{name}.csv", where))
    print("table: ", f"figures/{name}.csv")


def dots(ax, x, rows, key, color, offset=0.0, scale=1.0):
    """each dot = one training seed; hollow = that policy missed the goal on some patients.
    the black bar is the mean over seeds."""
    values = np.array([r[key] * scale for r in rows])
    jitter = np.linspace(-0.09, 0.09, len(values)) if len(values) > 1 else [0.0]
    for j, r, v in zip(jitter, rows, values):
        ax.scatter(x + offset + j, v, s=16, zorder=3, linewidths=1.0,
                   facecolors=color if r["success"] == 1.0 else "white", edgecolors=color)
    ax.hlines(values.mean(), x + offset - 0.17, x + offset + 0.17, color="#222222", lw=1.3, zorder=4)


def trajectory_grid(methods, lines, q_line=None):
    """the fixed-start patient: tumor, normal cells, infusion and deviation for each method.
    methods = [(algorithm, row name)] or [(algorithm, row name, seed)]; lines = [(folder, seed, label, color)].
    q_line = (folder, seed) adds q learning as a dashed gray reference."""
    panels = [("tumor", "Tumor cells T"), ("normal", "Normal cells N"),
              ("infusion", "Infusion u (mg/L/day)"), ("error", "Deviation D")]
    n = len(methods)
    fig, axes = plt.subplots(n, 4, figsize=(7.0, 1.0 + 1.3 * n), layout="constrained", sharex=True, squeeze=False)
    fig.get_layout_engine().set(h_pad=0.02)

    def draw(row, traj, color, label, style="-", width=1.4):
        days = [r["day"] for r in traj]
        for col, (key, _) in enumerate(panels):
            values = [r[key] for r in traj]
            if key == "infusion":
                axes[row, col].step(days, values, where="post", color=color, ls=style, lw=width - 0.2, label=label)
            else:
                axes[row, col].plot(days, values, color=color, ls=style, lw=width, label=label)

    def pick(folder, algorithm, seed):
        return [r for r in read(Path(folder) / "fixed_start_trajectories.csv")
                if r["algorithm"] == algorithm and int(r["seed"]) == seed]

    for row, method in enumerate(methods):
        algorithm, row_name = method[0], method[1]
        row_seed = method[2] if len(method) > 2 else None
        if q_line is not None:
            draw(row, pick(q_line[0], "q", row_seed if row_seed is not None else q_line[1]),
                 "#8a8a8a", "Q-learning (reference)", "--", 1.2)
        # earlier lines are drawn wider so a line hidden under an identical one still shows
        for i, (folder, seed, label, color) in enumerate(lines):
            draw(row, pick(folder, algorithm, row_seed if row_seed is not None else seed), color, label,
                 width=1.2 + 0.4 * (len(lines) - 1 - i))
        for col, (key, title) in enumerate(panels):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(title)
            if row == n - 1:
                ax.set_xlabel("Day")
            if key == "error":
                ax.axhline(0.03, color="#d62728", ls=":", lw=1.0, label="goal D = 0.03")
        axes[row, 0].set_ylabel(row_name, fontsize=8.5, fontweight="bold")
    handles, names = axes[0, 0].get_legend_handles_labels()
    goal_handles, goal_names = axes[0, 3].get_legend_handles_labels()
    fig.legend(handles + goal_handles[-1:], names + goal_names[-1:], loc="outside upper center",
               ncol=min(len(names) + 1, 6), frameon=False)
    return fig


def bar_figure(labels, panels, xlabel):
    """bar = mean over the 3 seeds, dots = each seed. panels = [(title, values(label), log, number format)]"""
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.3), layout="constrained")
    for ax, (title, values, log, fmt) in zip(axes, panels):
        for x, label in enumerate(labels):
            v = values(label)
            ax.bar(x, np.mean(v), width=0.6, color=AC_COLOR, alpha=0.35, edgecolor=AC_COLOR, lw=1.0)
            ax.scatter(x + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=AC_COLOR, zorder=3,
                       edgecolors="white", linewidths=0.6)
            ax.annotate(fmt.format(np.mean(v)), (x, max(np.mean(v), max(v))), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color="#333333")
        ax.set_xticks(range(len(labels)), labels, fontsize=7)
        ax.set_title(title, fontsize=8)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 3)
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        if title.startswith("Goal"):
            ax.set_ylim(0, 115)
            ax.set_yticks(range(0, 101, 20))
    fig.supxlabel(xlabel, fontsize=7.5)
    return fig


def learning_speed(folder):
    """training steps until the last 20 training episodes averaged 60 steps (15 days) or less.
    training episodes end early only at the goal, so shorter episodes = reaching the goal sooner."""
    history = read(Path(folder) / "training_history.csv")
    settle = []
    for seed in sorted({int(r["seed"]) for r in history if r["algorithm"] == "ac"}):
        ends = [int(r["step"]) for r in history if r["algorithm"] == "ac" and int(r["seed"]) == seed]
        lengths = [e - s for s, e in zip([0] + ends[:-1], ends)]
        settle.append(next((ends[i] for i in range(19, len(lengths))
                            if np.mean(lengths[i - 19:i + 1]) <= 60), np.nan))
    return settle


def make_figures():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "font.family": "serif"})
    FIGURES.mkdir(exist_ok=True)
    listing = []
    selection = json.loads((RESULTS / "selection_final.json").read_text())
    cost, rate = selection["dose_cost"], selection["learning_rate"]
    exp1 = {c: RESULTS / "exp1_reward" / f"cost_{c:g}" for c in EXP1_DOSE_COSTS}
    exp2 = {r: RESULTS / "exp2_learning_rate" / f"lr_{r:g}" for r in EXP2_RATES}
    exp3 = {arch_name(a): RESULTS / "exp3_architecture" / f"arch_{arch_name(a)}" for a in EXP3_ARCHITECTURES}
    final = RESULTS / "final" / f"q_vs_ac_{arch_name(FINAL_ARCHITECTURE)}_cost_{cost:g}"

    # ---- Table 1: model parameters ----
    save_table("Table1_model_parameters",
               [{"parameter": k, "value": v} for k, v in vars(PARAMETERS).items()], listing,
               "Table 1, Project Description / Simulator")

    # ---- Table 2: decision problem ----
    save_table("Table2_decision_problem", [
        {"component": "State x", "definition": "Normal cells N, tumor cells T, immune cells I and drug concentration C."},
        {"component": "Observation z", "definition": "Q-learning: one of 20 ranges of the cell deviation score D. Actor-critic: (N, T, I, C/10)."},
        {"component": "Action a", "definition": "One of 20 infusion rates between 0 and 10 mg/L/day."},
        {"component": "Transition", "definition": "The simulator holds the rate for six hours and solves the four ODEs (RK45) to get the next state."},
        {"component": "Reward r", "definition": f"Fractional drop in D minus the drug cost lambda*u/10 (lambda = {cost:g}). If D stays the same or rises, the first part is zero."},
        {"component": "Objective", "definition": f"Maximize the expected discounted return R, gamma = {GAMMA}."},
        {"component": "Goal", "definition": "An episode ends when D <= 0.03 or after 600 steps (150 simulated days)."}],
        listing, "Table 2, Project Description / Decision Problem")

    # ---- the seed shown in the trajectory figures: the actor critic seed that did worst with the
    # paper's reward in experiment 1 (seed 2), so the same policy is followed through every experiment
    seed = int(min(seed_rows(exp1[0.0], "ac"), key=lambda r: (r["success"], -r["dose"]))["seed"])

    # ---- Figure 2 + Table 3: experiment 1, reward ----
    both = [("q", "Q-learning"), ("ac", "Actor–critic")]
    save_figure(trajectory_grid(both, [(exp1[0.0], seed, "paper's reward (λ = 0)", PALETTE[0]),
                                       (exp1[cost], seed, f"with drug cost λ = {cost:g}", PALETTE[1])]),
                "Figure2_exp1_reward_trajectories", listing,
                f"Figure 2, Experiment 1 (seed {seed}, fixed start (0.6, 0.6, 1, 0))")
    save_table("Table3_exp1_reward_results",
               [{"lambda": c, "algorithm": "Q" if a == "q" else "AC", **summary(seed_rows(f, a), cases_of(f))}
                for c, f in exp1.items() for a in ("q", "ac")],
               listing, "Table 3, Experiment 1 (3 seeds x 30 validation patients)")

    # ---- Figure 3: experiment 2, learning rate ----
    labels = [f"{r:g}" for r in exp2]
    rows_of = {f"{r:g}": seed_rows(f, "ac") for r, f in exp2.items()}
    save_figure(bar_figure(labels, [
                    ("Goal reached (% of patients)", lambda l: [100 * r["success"] for r in rows_of[l]], False, "{:,.0f}"),
                    ("Mean deviation D", lambda l: [r["error"] for r in rows_of[l]], False, "{:.4f}"),
                    ("Minimum normal cells N", lambda l: [r["min_normal"] for r in rows_of[l]], False, "{:.2f}"),
                    ("Total drug (mg/L, log)", lambda l: [r["dose"] for r in rows_of[l]], True, "{:,.0f}")],
                    f"Adam learning rate (64–64 network, drug cost {cost:g}, 3 seeds × 30 validation patients)"),
                "Figure3_exp2_learning_rate", listing, "Figure 3, Experiment 2")
    save_table("Figure3_data_learning_rate",
               [{"learning_rate": f"{r:g}", "seed": "mean of 3", **summary(seed_rows(f, "ac"), cases_of(f))}
                for r, f in exp2.items()]
               + [{"learning_rate": f"{r:g}", "seed": int(x["seed"]), "reliable_seeds": "",
                   "goal_patients": f"{round(x['success'] * cases_of(f))}/{cases_of(f)}",
                   "mean_D": round(x["error"], 4), "min_N": round(x["min_normal"], 3),
                   "drug_mg_per_L": round(x["dose"]), "return_R": round(x["discounted_return"], 3)}
                  for r, f in exp2.items() for x in seed_rows(f, "ac")],
               listing, "numbers behind Figure 3 (means, then each seed)")

    # ---- Figure 4 + Figure 5: experiment 3, architecture ----
    archs = list(exp3)
    save_figure(trajectory_grid([("ac", "Actor–critic")],
                                [(f, seed, a.replace("-", "–"), PALETTE[i]) for i, (a, f) in enumerate(exp3.items())],
                                q_line=(exp1[cost], seed)),
                "Figure4_exp3_architecture_trajectories", listing,
                f"Figure 4, Experiment 3 (seed {seed}, fixed start)")
    speed = {a: learning_speed(f) for a, f in exp3.items()}
    rows_of = {a: seed_rows(f, "ac") for a, f in exp3.items()}
    save_figure(bar_figure([a.replace("-", "–") for a in archs], [
                    ("Goal reached (% of patients)", lambda l: [100 * r["success"] for r in rows_of[l.replace("–", "-")]], False, "{:,.0f}"),
                    ("Mean deviation D", lambda l: [r["error"] for r in rows_of[l.replace("–", "-")]], False, "{:.4f}"),
                    ("Training steps until episodes\nreach the goal within 15 days", lambda l: speed[l.replace("–", "-")], False, "{:,.0f}")],
                    f"Hidden layers (learning rate {rate:g}, drug cost {cost:g}, 3 seeds × 30 validation patients)"),
                "Figure5_exp3_architecture", listing, "Figure 5, Experiment 3")
    save_table("Figure5_data_architecture",
               [{"hidden_layers": a, **summary(rows_of[a], cases_of(f)),
                 "learning_speed_steps_mean": round(float(np.nanmean(speed[a]))),
                 "learning_speed_steps_per_seed": " / ".join(f"{x:.0f}" for x in speed[a])}
                for a, f in exp3.items()],
               listing, "numbers behind Figure 5 (incl. learning speed, e.g. 4,038 vs 4,197 steps)")

    # ---- Table 4 + Figure 6 + Figure 7: final comparison ----
    g = {a: seed_rows(final, a) for a in ("q", "ac")}
    paired = {r["metric"]: r for r in read(final / "paired_comparison_summary.csv")}
    n_cases = cases_of(final)
    table = [{"metric": "Reliable seeds",
              "q_learning": f"{sum(r['success'] == 1.0 for r in g['q'])}/{len(g['q'])}",
              "actor_critic": f"{sum(r['success'] == 1.0 for r in g['ac'])}/{len(g['ac'])}",
              "ac_minus_q": "", "ci95_low": "", "ci95_high": ""}]
    for metric, label, digits in [("success", "Goal reached", 2), ("error", "Mean D", 4),
                                  ("min_normal", "Min N", 3), ("dose", "Drug (mg/L)", 0),
                                  ("discounted_return", "Return R", 3)]:
        r = paired[metric]
        if metric == "success":
            q_v = f"{round(r['q_mean'] * n_cases * len(g['q']))}/{n_cases * len(g['q'])}"
            ac_v = f"{round(r['actor_critic_mean'] * n_cases * len(g['ac']))}/{n_cases * len(g['ac'])}"
        else:
            q_v, ac_v = fmt(r["q_mean"], digits), fmt(r["actor_critic_mean"], digits)
        d = max(digits, 2) if digits else 0
        table.append({"metric": label, "q_learning": q_v, "actor_critic": ac_v,
                      "ac_minus_q": fmt(r["ac_minus_q_mean"], d), "ci95_low": fmt(r["bootstrap_95_low"], d),
                      "ci95_high": fmt(r["bootstrap_95_high"], d)})
    save_table("Table4_final_comparison", table, listing,
               f"Table 4, Final Comparison ({len(g['q'])} seeds x {n_cases} new patients, 95% paired bootstrap)")
    save_table("Table4_data_per_seed",
               [{"algorithm": "Q" if a == "q" else "AC", "seed": int(r["seed"]),
                 "goal_patients": f"{round(r['success'] * n_cases)}/{n_cases}", "mean_D": round(r["error"], 4),
                 "min_N": round(r["min_normal"], 3), "drug_mg_per_L": round(r["dose"]),
                 "return_R": round(r["discounted_return"], 3)} for a in ("q", "ac") for r in g[a]],
               listing, "each final seed (e.g. Q seeds 10 and 13 never reach the goal)")
    final_seeds = sorted({int(r["seed"]) for r in read(final / "fixed_start_trajectories.csv")})
    save_figure(trajectory_grid(both, [(final, s, f"seed {s}", PALETTE[i]) for i, s in enumerate(final_seeds)]),
                "Figure6_final_trajectories", listing, "Figure 6, Final Comparison (each test seed, fixed start)")

    history = read(final / "training_history.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    block = 1000
    for a in ("q", "ac"):
        per_seed = []
        for s in sorted({r["seed"] for r in history if r["algorithm"] == a}):
            rows = [r for r in history if r["algorithm"] == a and r["seed"] == s]
            steps = np.array([r["step"] for r in rows])
            values = np.array([r["episode_discounted_return"] for r in rows])
            edges = np.arange(0, steps.max() + block, block)
            per_seed.append([values[(steps > lo) & (steps <= lo + block)].mean()
                             if np.any((steps > lo) & (steps <= lo + block)) else np.nan for lo in edges[:-1]])
        per_seed = np.array(per_seed)
        centers = edges[:-1] + block / 2
        ax1.fill_between(centers, np.nanmin(per_seed, 0), np.nanmax(per_seed, 0), color=COLORS[a], alpha=0.18, lw=0)
        ax1.plot(centers, np.nanmean(per_seed, 0), color=COLORS[a], lw=1.5, label=NAMES[a])
        dots(ax2, 0 if a == "q" else 1, g[a], "discounted_return", COLORS[a])
    ax1.set_xlabel("Training transitions")
    ax1.set_ylabel("Episode return R")
    ax1.set_title(f"Training return (drug cost {cost:g}); line = mean, band = range over seeds")
    ax1.legend(frameon=False, loc="lower right")
    ax2.set_xticks([0, 1], ["Q-learning", "Actor–critic"])
    ax2.set_xlim(-0.5, 1.5)
    ax2.set_title("Evaluation return R per training seed")
    save_figure(fig, "Figure7_final_return", listing, "Figure 7, Final Comparison")

    # ---- the other final runs that sentences in the paper refer to ----
    rows = []
    for folder in sorted((RESULTS / "final").glob("q_vs_ac_*")):
        if not (folder / "run_settings.json").exists():
            continue
        network, run_cost = folder.name.split("_")[3], float(folder.name.split("_cost_")[1])
        for a in ("q", "ac"):
            rows.append({"run": folder.name, "network": network, "drug_cost": run_cost,
                         "used_for": ("main final comparison (Table 4)" if folder == final else
                                      "paper's reward on the final test (Discussion)" if run_cost == 0 else
                                      "network the selection rule picked (Experiment 3)"),
                         "algorithm": "Q" if a == "q" else "AC", **summary(seed_rows(folder, a), cases_of(folder))})
    save_table("Text_all_final_runs", rows, listing,
               "sentences in the text: 32-32 final (AC 3/5 seeds) and the paper's reward final (5/5 both)")

    with open(FIGURES / "LIST.md", "w") as f:
        f.write("# Figures and tables for the paper\n\nMade by `python main.py` from results/. "
                "PNG = figure, CSV = table or the numbers behind a figure.\n\n| File | Where it goes |\n|---|---|\n")
        for name, where in listing:
            f.write(f"| {name} | {where} |\n")
    print("list:   figures/LIST.md")


if __name__ == "__main__":
    os.chdir(HERE)
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "fresh":
        shutil.rmtree(RESULTS, ignore_errors=True)   # start over: every run is done again
    if command in ("run", "fresh"):
        run_everything()
        print("\n=== step 5 of 5: figures and tables ===", flush=True)
        make_figures()
    elif command == "figures":
        make_figures()
    else:
        print("use: python main.py fresh      (rerun every experiment from scratch, then make the figures)\n"
              "     python main.py            (run what is not finished yet, then make the figures)\n"
              "     python main.py figures    (only remake the figures from results/)")
