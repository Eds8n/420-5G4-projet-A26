import gymnasium as gym
import numpy as np
import argparse
import csv
import time
from pathlib import Path

from neural_network import NeuralNetwork
from evolution import GeneticAlgorithm


POPULATION_SIZE = 100
MAX_STEPS = 500
SEED = 42

BASE_DIR = Path(__file__).parent / "experiences"


def evaluate(env, brain, genome):

    brain.set_genome(genome)

    observation, info = env.reset(seed=SEED)

    initial_x = float(env.unwrapped.data.qpos[0])
    initial_y = float(env.unwrapped.data.qpos[1])

    torso_id = env.unwrapped.model.body("torso").id

    energy = 0
    upright_score = 0
    steps = 0
    terminated = False

    for _ in range(MAX_STEPS):

        output = brain.forward(observation)

        low = env.action_space.low
        high = env.action_space.high

        action = low + (output + 1) * (high - low) / 2

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        energy += np.sum(np.square(action))

        steps += 1

        # Évaluation de l'orientation du torse
        orientation = env.unwrapped.data.xmat[torso_id][8]

        upright_score += (
            max(0, orientation) * env.unwrapped.dt
        )

        if terminated or truncated:
            break

    final_x = float(env.unwrapped.data.qpos[0])
    final_y = float(env.unwrapped.data.qpos[1])

    distance = final_x - initial_x

    lateral_distance = abs(final_y - initial_y)

    duration = steps * env.unwrapped.dt

    speed = distance / duration if duration > 0 else 0

    # Pénalité lorsque l'humanoïde devient instable
    fall_penalty = 200 if terminated else 0

    # Fitness : équilibre dynamique et locomotion
    fitness = (
        500 * distance
        + 150 * duration
        + 50 * upright_score
        - 100 * lateral_distance
        - 0.1 * energy
        - fall_penalty
    )

    return fitness, distance, duration, speed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--generations",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--experience",
        default="experience_005"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    save_dir = BASE_DIR / args.experience

    if save_dir.exists() and not args.resume:

        print("Cette expérience existe déjà.")
        print("Utilisez --resume ou un autre nom.")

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

        print(f"Reprise à la génération {start_generation}")

    else:

        population = [
            NeuralNetwork(
                input_size,
                output_size
            ).get_genome()
            for _ in range(POPULATION_SIZE)
        ]

        with open(history_file, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "generation",
                "best_score",
                "average_score",
                "distance",
                "duration",
                "speed"
            ])

    start_time = time.time()

    print("=== DARWIN : DIVERSITÉ GÉNÉTIQUE ===")

    try:

        for generation in range(
            start_generation,
            args.generations + 1
        ):

            results = [
                evaluate(env, brain, genome)
                for genome in population
            ]

            scores = [
                result[0]
                for result in results
            ]

            best_index = int(np.argmax(scores))

            score, distance, duration, speed = (
                results[best_index]
            )

            average = np.mean(scores)

            # Sauvegarder le meilleur individu
            np.save(
                save_dir / f"generation_{generation:03d}.npy",
                population[best_index]
            )

            # Enregistrer les résultats
            with open(history_file, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow([
                    generation,
                    score,
                    average,
                    distance,
                    duration,
                    speed
                ])

            # Produire la prochaine génération
            population = ga.next_generation(
                population,
                scores
            )

            # Sauvegarder la population
            np.savez(
                checkpoint,
                population=np.array(population),
                generation=generation
            )

            elapsed = time.time() - start_time

            print(
                f"Gén. {generation:04d} | "
                f"Fitness : {score:.2f} | "
                f"Distance : {distance:.2f} m | "
                f"Durée : {duration:.2f} s | "
                f"Vitesse : {speed:.2f} m/s | "
                f"Temps : {elapsed:.1f}s",
                flush=True
            )

    except KeyboardInterrupt:

        print("\nEntraînement interrompu.")
        print("Dernière sauvegarde conservée.")

    finally:

        env.close()


if __name__ == "__main__":
    main()
