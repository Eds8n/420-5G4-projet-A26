"""DARWIN Foundation 001: apprentissage de l'equilibre statique."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from neural_network import NeuralNetwork
from evolution_007 import GeneticAlgorithm

POPULATION_SIZE = 200
MAX_STEPS = 500
SEED = 42
BASE_DIR = Path(__file__).parent / 'experiences'
FIELDS = ('fitness', 'duration', 'stable_time', 'longest_stable',
          'mean_tilt_deg', 'height_error', 'drift', 'angular_motion',
          'foot_contact_time', 'terminated', 'passed')


def evaluate(env, brain, genome):
    brain.set_genome(genome)
    observation, _ = env.reset(seed=SEED)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = env.unwrapped.dt
    torso = model.body('torso').id
    floor = model.geom('floor').id
    feet = {model.body('left_foot').id, model.body('right_foot').id}
    foot_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] in feet}
    origin = data.qpos[:3].copy()
    stable_time = streak = longest = tilt_sum = 0.0
    height_error = drift = angular_motion = contact_time = energy = 0.0
    terminated = truncated = False
    low, high = env.action_space.low, env.action_space.high

    for tick in range(1, MAX_STEPS + 1):
        action = low + (brain.forward(observation) + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)
        upright = float(np.clip(data.xmat[torso][8], -1, 1))
        tilt = float(np.degrees(np.arccos(upright)))
        height = abs(float(data.qpos[2] - origin[2]))
        displacement = float(np.linalg.norm(data.qpos[:2] - origin[:2]))
        contacts = set()
        for k in range(data.ncon):
            c = data.contact[k]
            if c.geom1 == floor and c.geom2 in foot_geoms:
                contacts.add(int(model.geom_bodyid[c.geom2]))
            elif c.geom2 == floor and c.geom1 in foot_geoms:
                contacts.add(int(model.geom_bodyid[c.geom1]))
        both_feet = len(contacts) == 2
        # Une posture stable autorise une inclinaison et une flexion moderees.
        stable = (not terminated and tilt <= 20 and height <= .20
                  and displacement <= .30 and bool(contacts))
        if stable:
            stable_time += dt
            streak += dt
            longest = max(longest, streak)
        else:
            streak = 0.0
        tilt_sum += tilt * dt
        height_error += height * dt
        drift += displacement * dt
        angular_motion += float(np.linalg.norm(data.qvel[3:6])) * dt
        contact_time += dt if both_feet else 0.0
        energy += float(np.sum(action ** 2)) * dt
        if terminated or truncated:
            break

    duration = tick * dt
    passed = (tick == MAX_STEPS and not terminated
              and longest >= .95 * MAX_STEPS * dt and stable)
    # Recompenses: duree, stabilite continue et appuis.
    # Penalites: inclinaison, hauteur, derive, rotation, effort et terminaison.
    fitness = (100 * duration + 200 * stable_time + 150 * longest
               + 20 * contact_time + 300 * int(passed)
               - 2 * tilt_sum - 100 * height_error - 80 * drift
               - 15 * angular_motion - .5 * energy - 300 * int(terminated))
    return (fitness, duration, stable_time, longest, tilt_sum / duration,
            height_error, drift, angular_motion, contact_time, terminated, passed)


def init_worker():
    global worker_env, worker_brain
    worker_env = gym.make('Humanoid-v5')
    worker_brain = NeuralNetwork(worker_env.observation_space.shape[0],
                                 worker_env.action_space.shape[0])


def evaluate_worker(genome):
    return evaluate(worker_env, worker_brain, genome)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--experience', default='foundation_001')
    parser.add_argument('--seed-genome', default='experience_010/generation_063.npy')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.generations, args.workers) < 1:
        parser.error('generations et workers doivent etre positifs')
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
    ga = GeneticAlgorithm(population_size=POPULATION_SIZE, mutation_rate=.05,
                          mutation_strength=.03, elite_count=5)
    pool = None
    try:
        if args.resume:
            with np.load(checkpoint) as state:
                population = [g.copy() for g in state['population']]
                start = int(state['generation']) + 1
                np.random.set_state(('MT19937', state['rng_keys'], int(state['rng_pos']),
                                     int(state['rng_gauss']), float(state['rng_cached'])))
        else:
            path = BASE_DIR / args.seed_genome
            if not path.is_file():
                parser.error(f'genome introuvable: {path}')
            champion = np.load(path)
            brain.set_genome(champion)  # Verifie la compatibilite du genome.
            population = [champion.copy()]
            population += [ga.mutate(champion) for _ in range(139)]
            population += [ga.create_random_genome(champion.size) for _ in range(60)]
            directory.mkdir(parents=True)
            with history.open('w', newline='') as f:
                csv.writer(f).writerow(('generation', 'average_score', *FIELDS))
            start = 1
        if args.workers > 1:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=init_worker)
        start_time = time.monotonic()
        print(f'Foundation 001 | Population {POPULATION_SIZE} | Workers {args.workers}')
        for generation in range(start, args.generations + 1):
            results = (pool.map(evaluate_worker, population, chunksize=1) if pool
                       else [evaluate(env, brain, g) for g in population])
            scores = np.array([r[0] for r in results])
            if not np.all(np.isfinite(scores)):
                raise RuntimeError('fitness non finie')
            best = int(np.argmax(scores))
            r = results[best]
            np.save(directory / f'generation_{generation:03d}.npy', population[best])
            eligible = [i for i, result in enumerate(results) if result[-1]]
            if eligible:
                winner = max(eligible, key=lambda i: scores[i])
                np.save(directory / 'standing_validated.npy', population[winner])
            population = ga.next_generation(population, scores)
            with history.open('a', newline='') as f:
                csv.writer(f).writerow((generation, float(scores.mean()), *r))
            rng = np.random.get_state()
            tmp = directory / 'checkpoint.tmp.npz'
            np.savez(tmp, population=np.array(population), generation=generation,
                     rng_keys=rng[1], rng_pos=rng[2], rng_gauss=rng[3], rng_cached=rng[4])
            tmp.replace(checkpoint)
            print(f'Gen {generation:04d} | Fitness {r[0]:.2f} | Survie {r[1]:.2f}s '
                  f'| Stable {r[2]:.2f}s | Stable continu {r[3]:.2f}s '
                  f'| Torse {r[4]:.1f} deg | Deux appuis {r[8]:.2f}s '
                  f'| Valides {len(eligible)} | Temps {time.monotonic()-start_time:.1f}s', flush=True)
            if eligible:
                print('Objectif atteint sur seed 42; verifier le replay et autres seeds.', flush=True)
                break
    except KeyboardInterrupt:
        print('Interruption: dernier checkpoint termine conserve, si disponible.')
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        env.close()


if __name__ == '__main__':
    main()
