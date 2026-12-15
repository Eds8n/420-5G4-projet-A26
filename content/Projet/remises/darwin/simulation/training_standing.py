"""DARWIN - entraînement de référence : équilibre debout."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import multiprocessing as mp
from pathlib import Path
import time

import gymnasium as gym
import numpy as np

from neural_network import NeuralNetwork
from evolution import GeneticAlgorithm

POPULATION_SIZE = 200
MAX_STEPS = 500
SEED = 42
BASE_DIR = Path(__file__).resolve().parent / "experiences"

_env = None
_brain = None


def init_worker():
    global _env, _brain
    _env = gym.make("Humanoid-v5")
    _brain = NeuralNetwork(
        _env.observation_space.shape[0],
        _env.action_space.shape[0]
    )


def evaluate(genome):
    env, brain = _env, _brain
    brain.set_genome(genome)
    observation, _ = env.reset(seed=SEED)
    data = env.unwrapped.data
    dt = env.unwrapped.dt
    torso = env.unwrapped.model.body("torso").id
    origin = data.qpos[:3].copy()

    upright_time = 0.0
    stable_time = 0.0
    streak = 0.0
    longest = 0.0
    height_error = 0.0
    drift = 0.0
    energy = 0.0
    terminated = False
    truncated = False
    low, high = env.action_space.low, env.action_space.high

    for step in range(1, MAX_STEPS + 1):
        output = brain.forward(observation)
        action = low + (output + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)

        upright = float(np.clip(data.xmat[torso][8], -1, 1))
        height = abs(float(data.qpos[2] - origin[2]))
        displacement = float(np.linalg.norm(data.qpos[:2] - origin[:2]))

        upright_time += max(0.0, upright) * dt
        height_error += height * dt
        drift += displacement * dt
        energy += float(np.sum(action ** 2)) * dt

        # Critères de stabilité simples, à ajuster après observation.
        stable = (not terminated and upright >= np.cos(np.deg2rad(20))
                  and height <= 0.20 and displacement <= 0.30)
        if stable:
            stable_time += dt
            streak += dt
            longest = max(longest, streak)
        else:
            streak = 0.0

        if terminated or truncated:
            break

    duration = step * dt
    fitness = (
        200 * duration
        + 100 * upright_time
        - 100 * height_error
        - 100 * drift
        - 0.5 * energy
        - 300 * int(terminated)
    )
    passed = (step == MAX_STEPS and not terminated and stable
              and longest >= 0.95 * MAX_STEPS * dt)
    return fitness, duration, stable_time, longest, passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--experience", default="standing_001")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.generations < 1:
        parser.error("workers et generations doivent être positifs")

    directory = BASE_DIR / args.experience
    checkpoint = directory / "checkpoint.npz"
    history = directory / "history.csv"
    if args.resume and not checkpoint.exists():
        parser.error("Checkpoint introuvable")
    if not args.resume and directory.exists():
        parser.error("Expérience existante : utilisez --resume ou un autre nom")

    np.random.seed(SEED)
    ga = GeneticAlgorithm(population_size=POPULATION_SIZE,
                          mutation_rate=0.05, mutation_strength=0.03)

    if args.resume:
        with np.load(checkpoint) as saved:
            population = list(saved["population"])
            start = int(saved["generation"]) + 1
            np.random.set_state(("MT19937", saved["rng_keys"],
                                 int(saved["rng_pos"]),
                                 int(saved["rng_has_gauss"]),
                                 float(saved["rng_cached_gaussian"])))
    else:
        directory.mkdir(parents=True)
        env = gym.make("Humanoid-v5")
        try:
            population = [
                NeuralNetwork(env.observation_space.shape[0],
                              env.action_space.shape[0]).get_genome()
                for _ in range(POPULATION_SIZE)
            ]
        finally:
            env.close()
        start = 1
        with history.open("w", newline="") as file:
            csv.writer(file).writerow([
                "generation", "fitness", "average", "duration",
                "stable_time", "longest", "validated_count"
            ])

    started = time.monotonic()
    try:
        with mp.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
            for generation in range(start, args.generations + 1):
                results = pool.map(evaluate, population, chunksize=1)
                scores = [result[0] for result in results]
                best = int(np.argmax(scores))
                fitness, duration, stable, longest, _ = results[best]
                eligible = [i for i, result in enumerate(results) if result[4]]
                np.save(directory / f"generation_{generation:03d}.npy", population[best])
                if eligible:
                    winner = max(eligible, key=lambda i: scores[i])
                    np.save(directory / "standing_validated.npy", population[winner])

                with history.open("a", newline="") as file:
                    csv.writer(file).writerow([
                        generation, fitness, np.mean(scores), duration,
                        stable, longest, len(eligible)
                    ])

                population = ga.next_generation(population, scores)
                rng = np.random.get_state()
                temporary = directory / "checkpoint.tmp.npz"
                np.savez(temporary, population=np.asarray(population),
                         generation=generation, rng_keys=rng[1],
                         rng_pos=rng[2], rng_has_gauss=rng[3],
                         rng_cached_gaussian=rng[4])
                temporary.replace(checkpoint)

                print(f"Gén. {generation:04d} | Fitness {fitness:.2f} | "
                      f"Survie {duration:.2f}s | Stable {stable:.2f}s | "
                      f"Continu {longest:.2f}s | Validés {len(eligible)} | "
                      f"Temps {time.monotonic() - started:.1f}s", flush=True)
                if eligible:
                    print("Objectif de stabilité atteint selon les critères du test.")
                    break
    except KeyboardInterrupt:
        print("Entraînement interrompu. Dernier checkpoint complet conservé.")


if __name__ == "__main__":
    main()
