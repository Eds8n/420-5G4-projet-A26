import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import gymnasium as gym
import numpy as np
import argparse
import csv
import time
from pathlib import Path

from neural_network import NeuralNetwork
from evolution_007 import GeneticAlgorithm


POPULATION_SIZE = 100
MAX_STEPS = 500
SEED = 42

BASE_DIR = Path(__file__).parent / "experiences"


def foot_contact(data, foot_id, floor_id):

    for contact in data.contact:

        if (
            contact.geom1 == foot_id
            and contact.geom2 == floor_id
        ) or (
            contact.geom2 == foot_id
            and contact.geom1 == floor_id
        ):
            return True

    return False


def evaluate(env, brain, genome):

    brain.set_genome(genome)
    observation, _ = env.reset(seed=SEED)

    model = env.unwrapped.model
    data = env.unwrapped.data
    dt = env.unwrapped.dt

    torso_id = model.body("torso").id

    initial_position = data.qpos[:2].copy()
    initial_height = float(data.qpos[2])

    upright_score = 0.0
    height_error = 0.0
    angular_motion = 0.0
    linear_motion = 0.0
    energy = 0.0
    drift = 0.0

    steps = 0
    terminated = False

    low = env.action_space.low
    high = env.action_space.high

    for _ in range(MAX_STEPS):

        output = brain.forward(observation)

        action = low + (
            (output + 1.0) * (high - low) / 2.0
        )

        observation, _, terminated, truncated, _ = (
            env.step(action)
        )

        steps += 1

        orientation = float(
            data.xmat[torso_id][8]
        )

        upright_score += max(0.0, orientation) * dt

        height_error += abs(
            float(data.qpos[2]) - initial_height
        ) * dt

        angular_motion += np.linalg.norm(
            data.qvel[3:6]
        ) * dt

        linear_motion += np.linalg.norm(
            data.qvel[:2]
        ) * dt

        drift += np.linalg.norm(
            data.qpos[:2] - initial_position
        ) * dt

        energy += np.sum(action ** 2) * dt

        if terminated or truncated:
            break

    duration = steps * dt

    distance = float(np.linalg.norm(
        data.qpos[:2] - initial_position
    ))

    speed = distance / max(duration, dt)

    fall_penalty = 300.0 if terminated else 0.0

    survival_bonus = (
        500.0
        if steps == MAX_STEPS and not terminated
        else 0.0
    )

    fitness = (
        200.0 * duration
        + 150.0 * upright_score
        + survival_bonus
        - 100.0 * height_error
        - 30.0 * angular_motion
        - 40.0 * linear_motion
        - 50.0 * drift
        - 0.5 * energy
        - fall_penalty
    )

    return (
        fitness,
        distance,
        duration,
        speed,
        0,
        0.0
    )


worker_env = None
worker_brain = None


def init_worker():
    global worker_env, worker_brain

    worker_env = gym.make("Humanoid-v5")

    worker_brain = NeuralNetwork(
        worker_env.observation_space.shape[0],
        worker_env.action_space.shape[0]
    )


def evaluate_worker(genome):
    return evaluate(worker_env, worker_brain, genome)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--generations",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--experience",
        default="experience_010"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=6
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers doit être supérieur à 0")

    np.random.seed(SEED)

    save_dir = BASE_DIR / args.experience

    if save_dir.exists() and not args.resume:

        print("Cette expérience existe déjà.")
        print("Utilisez --resume pour continuer.")

        return

    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = save_dir / "checkpoint.npz"
    history_file = save_dir / "history.csv"

    env = gym.make("Humanoid-v5")

    input_size = env.observation_space.shape[0]
    output_size = env.action_space.shape[0]

    brain = NeuralNetwork(input_size, output_size)

    ga = GeneticAlgorithm(
        population_size=POPULATION_SIZE
    )

    start_generation = 1
    best_ever = float("-inf")
    stagnation = 0

    if args.resume:

        if not checkpoint.exists():

            print("Aucune sauvegarde disponible.")
            env.close()
            return

        with np.load(checkpoint) as data:

            population = [
                genome.copy()
                for genome in data["population"]
            ]

            start_generation = int(data["generation"]) + 1

            best_ever = float(data["best_ever"])
            stagnation = int(data["stagnation"])

            np.random.set_state((
                "MT19937",
                data["rng_keys"],
                int(data["rng_position"]),
                int(data["rng_has_gauss"]),
                float(data["rng_cached_gaussian"])
            ))

        print(f"Reprise à la génération {start_generation}")

    else:

        # Réutilisation des champions de l'expérience 007
        previous_dir = BASE_DIR / "experience_007"

        champions = [
            np.load(previous_dir / "generation_143.npy"),
            np.load(previous_dir / "generation_367.npy"),
            np.load(previous_dir / "generation_692.npy")
        ]

        population = [
            genome.copy()
            for genome in champions
        ]

        # Variations des anciens champions
        while len(population) < 70:

            champion = champions[
                np.random.randint(len(champions))
            ]

            population.append(
                ga.mutate(champion)
            )

        # Nouveaux individus aléatoires
        while len(population) < POPULATION_SIZE:

            population.append(
                NeuralNetwork(
                    input_size,
                    output_size
                ).get_genome()
            )

        with open(history_file, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "generation",
                "best_score",
                "average_score",
                "distance",
                "duration",
                "speed",
                "alternating_steps",
                "foot_sliding"
            ])

    start_time = time.time()

    print("=== DARWIN : EXPÉRIENCE 010 - FOUNDATION ===")
    print("Objectif : équilibre et stabilité")

    pool = None

    print(f"Processus utilisés : {args.workers}")

    try:
        if args.workers > 1:
            pool = mp.get_context("spawn").Pool(
                processes=args.workers,
                initializer=init_worker
            )

        for generation in range(
            start_generation,
            args.generations + 1
        ):

            if pool is None:
                results = [
                    evaluate(env, brain, genome)
                    for genome in population
                ]
            else:
                results = pool.map(
                    evaluate_worker,
                    population,
                    chunksize=1
                )

            scores = [
                result[0]
                for result in results
            ]

            best_index = int(np.argmax(scores))

            (
                score,
                distance,
                duration,
                speed,
                alternating_steps,
                foot_sliding
            ) = results[best_index]

            average = np.mean(scores)

            np.save(
                save_dir / f"generation_{generation:03d}.npy",
                population[best_index]
            )

            with open(history_file, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow([
                    generation,
                    score,
                    average,
                    distance,
                    duration,
                    speed,
                    alternating_steps,
                    foot_sliding
                ])

            if score > best_ever + 0.000001:
                best_ever = score
                stagnation = 0
            else:
                stagnation += 1

            ga.mutation_rate = 0.02
            ga.mutation_strength = 0.02

            population = ga.next_generation(
                population,
                scores
            )

            rng_state = np.random.get_state()

            np.savez(
                checkpoint,
                population=np.array(population),
                generation=generation,
                best_ever=best_ever,
                stagnation=stagnation,
                rng_keys=rng_state[1],
                rng_position=rng_state[2],
                rng_has_gauss=rng_state[3],
                rng_cached_gaussian=rng_state[4]
            )

            elapsed = time.time() - start_time

            completed = generation - start_generation + 1
            average_time = elapsed / completed
            remaining = args.generations - generation
            eta = remaining * average_time

            print(
                f"Gén. {generation:04d} | "
                f"Fitness : {score:.2f} | "
                f"Distance : {distance:.2f} m | "
                f"Durée : {duration:.2f} s | "
                f"Pas : {alternating_steps} | "
                f"Glissement : {foot_sliding:.2f} m | "
                f"Mutation : {ga.mutation_rate * 100:.0f}% | "
                f"Stagnation : {stagnation} | "
                f"Temps : {elapsed:.1f}s | "
                f"Moyenne : {average_time:.2f}s/gen | "
                f"Restant : {eta / 60:.1f} min",
                flush=True
            )

    except KeyboardInterrupt:

        print("\nEntraînement interrompu.")
        print("Dernière sauvegarde conservée.")

    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

        env.close()


if __name__ == "__main__":
    main()
