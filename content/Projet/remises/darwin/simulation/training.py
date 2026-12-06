import gymnasium as gym
import numpy as np
import time
from pathlib import Path

from neural_network import NeuralNetwork
from evolution import GeneticAlgorithm


POPULATION_SIZE = 30
GENERATIONS = 100
MAX_STEPS = 500

SAVE_DIR = Path(__file__).parent / "generations"


def evaluate(env, brain, genome):

    brain.set_genome(genome)

    observation, info = env.reset(seed=42)

    score = 0

    for _ in range(MAX_STEPS):

        output = brain.forward(observation)

        low = env.action_space.low
        high = env.action_space.high

        action = low + (output + 1) * (high - low) / 2

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        score += reward

        if terminated or truncated:
            break

    return score


def main():

    SAVE_DIR.mkdir(exist_ok=True)

    # Aucun affichage pendant l'entraînement
    env = gym.make("Humanoid-v5")

    input_size = env.observation_space.shape[0]
    output_size = env.action_space.shape[0]

    brain = NeuralNetwork(input_size, output_size)

    ga = GeneticAlgorithm(
        population_size=POPULATION_SIZE
    )

    # Création de la population initiale
    population = [
        NeuralNetwork(
            input_size, output_size
        ).get_genome()
        for _ in range(POPULATION_SIZE)
    ]

    history = []
    start_time = time.time()

    print("=== DARWIN : ENTRAÎNEMENT ===")

    try:
        for generation in range(1, GENERATIONS + 1):

            scores = [
                evaluate(env, brain, genome)
                for genome in population
            ]

            best_index = np.argmax(scores)
            best_score = scores[best_index]
            average_score = np.mean(scores)

            # Sauvegarde du meilleur génome
            np.save(
                SAVE_DIR / f"generation_{generation:03d}.npy",
                population[best_index]
            )

            history.append([
                generation,
                best_score,
                average_score
            ])

            np.savetxt(
                SAVE_DIR / "history.csv",
                history,
                delimiter=",",
                header="generation,best,average",
                comments=""
            )

            elapsed = time.time() - start_time

            print(
                f"Generation {generation:03d} | "
                f"Meilleur : {best_score:.2f} | "
                f"Moyenne : {average_score:.2f} | "
                f"Temps : {elapsed:.1f}s",
                flush=True
            )

            population = ga.next_generation(
                population, scores
            )

    except KeyboardInterrupt:
        print("\nEntraînement interrompu.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
