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

from neural_network_011 import NeuralNetwork
from evolution_007 import GeneticAlgorithm


POPULATION_SIZE = 200
ISLAND_SIZE = 50
MIGRATION_INTERVAL = 20
MUTATION_RATES = [0.01, 0.02, 0.05, 0.10]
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
    brain.reset_memory()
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
        default="experience_012"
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

    islands = [
        GeneticAlgorithm(
            population_size=ISLAND_SIZE,
            mutation_rate=rate,
            mutation_strength=rate,
            elite_count=3,
            random_rate=0.10,
            crossover_rate=0.20
        )
        for rate in MUTATION_RATES
    ]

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

        # Population de départ : expérience 011
        previous_dir = BASE_DIR / "experience_011"

        champion = np.load(
            previous_dir / "generation_100.npy"
        )

        with np.load(previous_dir / "checkpoint.npz") as data:
            previous_population = data["population"].copy()

        population = []

        for ga in islands:

            # Chaque îlot conserve le champion
            population.append(champion.copy())

            for _ in range(29):
                parent = previous_population[
                    np.random.randint(len(previous_population))
                ]
                population.append(ga.mutate(parent))

            for _ in range(20):
                population.append(
                    ga.create_random_genome(len(champion))
                )

        assert len(population) == POPULATION_SIZE

        print("4 ilots de 50 individus initialises.")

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

    print("=== DARWIN : EXPÉRIENCE 012 - GENETIC ISLANDS ===")
    print("Objectif : diversité génétique et équilibre")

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

            # Evolution indépendante des quatre îlots
            next_population = []
            island_champions = []
            island_scores = []

            diversity = float(
                np.std(np.asarray(population), axis=0).mean()
            )

            for i, ga in enumerate(islands):

                begin = i * ISLAND_SIZE
                end = begin + ISLAND_SIZE

                group = population[begin:end]
                group_scores = scores[begin:end]

                best_local = int(np.argmax(group_scores))

                island_champions.append(
                    group[best_local].copy()
                )

                island_scores.append(
                    group_scores[best_local]
                )

                next_population.extend(
                    ga.next_generation(group, group_scores)
                )

            # Migration circulaire des champions
            if generation % MIGRATION_INTERVAL == 0:

                for i, champion in enumerate(island_champions):

                    destination = (i + 1) % len(islands)

                    slot = (
                        (destination + 1) * ISLAND_SIZE - 1
                    )

                    next_population[slot] = champion.copy()

                print("Migration des champions effectuee.")

            population = next_population

            print(
                "Ilots : " +
                " | ".join(
                    f"{chr(65+i)}={value:.2f}"
                    for i, value in enumerate(island_scores)
                ) +
                f" | Diversite : {diversity:.6f}"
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
                f"Ilots : 4 | "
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
