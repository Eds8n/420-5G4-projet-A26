"""DARWIN 016: curriculum neuroevolution, no scripted actions."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
import gymnasium as gym
from neural_network import NeuralNetwork
from evolution_007 import GeneticAlgorithm

POPULATION_SIZE = 200
MAX_STEPS = 500
SEED = 42
BASE_DIR = Path(__file__).parent / 'experiences'
NAMES = ('Mobilite', 'Equilibre', 'Premier pas', 'Marche')
FEET = ('left', 'right')
FIELDS = ('fitness', 'distance', 'duration', 'stable_time', 'flex_time',
          'left_range', 'right_range', 'left_support', 'right_support',
          'step_streak', 'sliding', 'lateral_path', 'passed')


def evaluate(env, brain, genome, phase):
    brain.set_genome(genome)
    obs, _ = env.reset(seed=SEED)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = env.unwrapped.dt
    torso = model.body('torso').id
    floor = model.geom('floor').id
    bodies = [model.body(f + '_foot').id for f in FEET]
    geoms = [model.geom(f + '_foot').id for f in FEET]
    knees = [int(model.joint(f + '_knee').qposadr[0]) for f in FEET]
    def contacts():
        pairs = {(int(c.geom1), int(c.geom2)) for c in data.contact}
        return np.array([(g, floor) in pairs or (floor, g) in pairs for g in geoms])
    pos = data.xpos[bodies].copy()
    contact = contacts()
    origin = data.qpos[:3].copy()
    previous = origin[:2].copy()
    knee_min = np.full(2, np.inf)
    knee_max = np.full(2, -np.inf)
    support = np.zeros(2)
    support_peak = np.zeros(2)
    takeoff = [None, None]
    air = np.zeros(2)
    clearance = np.zeros(2)
    supported_air = np.zeros(2)
    stable_time = flex_time = mobility = upright_time = 0.0
    sliding = lateral = energy = yaw_cost = 0.0
    step_quality = 0.0
    streak = best_streak = 0
    last = None
    low, high = env.action_space.low, env.action_space.high
    terminated = False
    for tick in range(1, MAX_STEPS + 1):
        action = low + (brain.forward(obs) + 1) * (high - low) / 2
        obs, _, terminated, truncated, _ = env.step(action)
        rotation = data.xmat[torso].reshape(3, 3)
        upright = float(rotation[2, 2])
        yaw = abs(np.arctan2(rotation[1, 0], rotation[0, 0]))
        new_pos = data.xpos[bodies].copy()
        new_contact = contacts()
        xy = data.qpos[:2].copy()
        lateral += abs(xy[1] - previous[1])
        previous = xy
        energy += float(np.sum(action ** 2))
        yaw_cost += yaw * dt
        upright_time += max(0, upright) * dt
        angles = np.maximum(0, -np.degrees(data.qpos[knees]))
        stable = (not terminated and upright > .90 and yaw < .65
                  and data.qpos[2] > origin[2] - .30 and np.any(new_contact))
        if stable:
            stable_time += dt
            knee_min = np.minimum(knee_min, angles)
            knee_max = np.maximum(knee_max, angles)
            # Smooth reward for moderate flexion of both knees, not deep squats.
            flex = np.clip((angles - 5) / 25, 0, 1) * np.clip((85 - angles) / 30, 0, 1)
            mobility += float(np.mean(flex)) * dt
            if np.all((angles >= 20) & (angles <= 65)):
                flex_time += dt
        for i in range(2):
            j = 1 - i
            if contact[i] and new_contact[i]:
                sliding += np.linalg.norm(new_pos[i, :2] - pos[i, :2])
            # Continuous single support with the opposite foot raised.
            if stable and new_contact[i] and not new_contact[j] and new_pos[j, 2] - new_pos[i, 2] >= .025:
                support[i] += dt
                support_peak[i] = max(support_peak[i], support[i])
            else:
                support[i] = 0
            if contact[i] and not new_contact[i]:
                takeoff[i] = pos[i].copy()
                air[i] = clearance[i] = supported_air[i] = 0
            if not new_contact[i] and takeoff[i] is not None:
                air[i] += dt
                clearance[i] = max(clearance[i], new_pos[i, 2] - takeoff[i][2])
                if stable and new_contact[j]:
                    supported_air[i] += dt
                    # Dense feedback before a complete step is discovered.
                    step_quality += dt * min(1, max(0, clearance[i]) / .05) * min(1, max(0, new_pos[i, 0] - takeoff[i][0]) / .12)
            if new_contact[i] and not contact[i]:
                valid = (takeoff[i] is not None and stable and new_contact[j]
                         and .06 <= air[i] <= .8 and clearance[i] >= .025
                         and supported_air[i] >= .06
                         and new_pos[i, 0] - takeoff[i][0] >= .08)
                if valid:
                    streak = streak + 1 if last != i else 1
                    last = i
                    best_streak = max(best_streak, streak)
                else:
                    streak, last = 0, None
                takeoff[i] = None
        if not stable and (upright < .8 or terminated or not np.any(new_contact)):
            streak, last = 0, None
        pos, contact = new_pos, new_contact
        if terminated or truncated:
            break
    duration = tick * dt
    distance = float(data.qpos[0] - origin[0])
    ranges = np.where(np.isfinite(knee_min), knee_max - knee_min, 0)
    ranges = np.clip(ranges, 0, 180)
    balance = 180 * np.sum(np.minimum(support_peak, .6)) + 180 * min(support_peak)
    common = (100 * stable_time + 40 * upright_time - 100 * sliding
              - 180 * lateral - 40 * yaw_cost - .05 * energy - 80 * terminated)
    mobility_score = 180 * mobility + 100 * flex_time + 2 * np.sum(np.minimum(ranges, 35))
    if phase == 1:
        score = common + mobility_score - 60 * abs(distance)
        passed = stable_time >= 2 and flex_time >= .4 and min(ranges) >= 15
    elif phase == 2:
        score = common + .35 * mobility_score + balance - 30 * abs(distance)
        passed = stable_time >= 2 and min(support_peak) >= .3
    elif phase == 3:
        score = common + .4 * balance + 180 * step_quality + 150 * best_streak + 200 * distance
        passed = best_streak >= 2 and distance >= .15
    else:
        score = common + .2 * balance + 100 * step_quality + 200 * best_streak + 500 * distance
        passed = best_streak >= 5 and distance >= .4
    return (float(score), distance, duration, stable_time, flex_time,
            float(ranges[0]), float(ranges[1]), float(support_peak[0]),
            float(support_peak[1]), best_streak, float(sliding), lateral, bool(passed))


worker_env = worker_brain = None

def init_worker():
    global worker_env, worker_brain
    worker_env = gym.make('Humanoid-v5')
    worker_brain = NeuralNetwork(worker_env.observation_space.shape[0], worker_env.action_space.shape[0])


def evaluate_worker(task):
    genome, phase = task
    return evaluate(worker_env, worker_brain, genome, phase)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--experience', default='experience_016')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.generations < 1:
        parser.error('workers et generations doivent etre positifs')
    directory = BASE_DIR / args.experience
    checkpoint = directory / 'checkpoint.npz'
    history = directory / 'history.csv'
    if args.resume and not checkpoint.is_file():
        parser.error('checkpoint introuvable')
    if not args.resume and directory.exists():
        parser.error('experience existante: utiliser --resume ou un autre nom')
    np.random.seed(SEED)
    env = gym.make('Humanoid-v5')
    brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
    ga = GeneticAlgorithm(population_size=POPULATION_SIZE, mutation_rate=.10, mutation_strength=.05)
    phase, start = 1, 1
    if args.resume:
        with np.load(checkpoint) as state:
            population = [g.copy() for g in state['population']]
            phase = int(state['phase'])
            start = int(state['generation']) + 1
            np.random.set_state(('MT19937', state['rng_keys'], int(state['rng_pos']), int(state['rng_gauss']), float(state['rng_cached'])))
    else:
        population = [NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0]).get_genome() for _ in range(POPULATION_SIZE)]
        directory.mkdir(parents=True)
        with history.open('w', newline='') as f:
            csv.writer(f).writerow(('generation', 'phase', 'average_score', *FIELDS, 'next_phase'))
    pool = None
    start_time = time.monotonic()
    try:
        if args.workers > 1:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=init_worker)
        for generation in range(start, args.generations + 1):
            results = (pool.map(evaluate_worker, [(g, phase) for g in population], chunksize=1)
                       if pool else [evaluate(env, brain, g, phase) for g in population])
            scores = np.array([r[0] for r in results])
            if not np.all(np.isfinite(scores)):
                raise RuntimeError('fitness non finie')
            best = int(np.argmax(scores))
            eligible = [i for i, r in enumerate(results) if r[-1]]
            winner = max(eligible, key=lambda i: scores[i]) if eligible else None
            next_phase = min(4, phase + 1) if eligible else phase
            np.save(directory / f'generation_{generation:03d}.npy', population[best])
            if winner is not None:
                np.save(directory / f'phase_{phase}_validated.npy', population[winner])
            next_population = ga.next_generation(population, scores)
            if winner is not None:
                next_population[-1] = population[winner].copy()
            r = results[best]
            with history.open('a', newline='') as f:
                csv.writer(f).writerow((generation, phase, float(scores.mean()), *r, next_phase))
            rng = np.random.get_state()
            tmp = directory / 'checkpoint.tmp.npz'
            np.savez(tmp, population=np.array(next_population), phase=next_phase, generation=generation,
                     rng_keys=rng[1], rng_pos=rng[2], rng_gauss=rng[3], rng_cached=rng[4])
            tmp.replace(checkpoint)
            print(f'Gen {generation:04d} | Phase {phase}: {NAMES[phase-1]} | Fitness {r[0]:.2f} | Stable {r[3]:.2f}s | Flexion {r[4]:.2f}s | Amplitude G/D {r[5]:.1f}/{r[6]:.1f} deg | Appui G/D {r[7]:.2f}/{r[8]:.2f}s | Pas consecutifs {r[9]} | Distance {r[1]:.2f}m | Temps {time.monotonic()-start_time:.1f}s', flush=True)
            if next_phase != phase:
                print(f'PHASE {phase} VALIDEE -> PHASE {next_phase}', flush=True)
            if phase == 4 and winner is not None:
                print('OBJECTIF DE MARCHE ATTEINT selon les mesures; verifier en replay.', flush=True)
                break
            phase, population = next_phase, next_population
    except KeyboardInterrupt:
        print('Interruption: dernier checkpoint termine conserve.')
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        env.close()

if __name__ == '__main__':
    main()
