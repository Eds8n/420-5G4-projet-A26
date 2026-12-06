import gymnasium as gym
import numpy as np
import argparse
from pathlib import Path

from neural_network import NeuralNetwork


SAVE_DIR = Path(__file__).parent / "generations"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "generation",
        type=int,
        help="Numéro de la génération à visualiser"
    )

    args = parser.parse_args()

    path = SAVE_DIR / (
        f"generation_{args.generation:03d}.npy"
    )

    if not path.exists():
        print("Cette génération n'existe pas.")
        return

    genome = np.load(path)

    env = gym.make(
        "Humanoid-v5",
        render_mode="human"
    )

    brain = NeuralNetwork(
        env.observation_space.shape[0],
        env.action_space.shape[0]
    )

    brain.set_genome(genome)

    print(f"DARWIN - Génération {args.generation}")

    try:
        while True:

            observation, info = env.reset(seed=42)
            score = 0
            steps = 0

            for _ in range(500):

                output = brain.forward(observation)

                low = env.action_space.low
                high = env.action_space.high

                action = low + (output + 1) * (
                    high - low
                ) / 2

                observation, reward, terminated, truncated, info = (
                    env.step(action)
                )

                score += reward
                steps += 1

                if terminated or truncated:
                    break

            print(
                f"Score : {score:.2f} | "
                f"Étapes : {steps}"
            )

    except KeyboardInterrupt:
        print("\nFin de la visualisation")

    finally:
        env.close()


if __name__ == "__main__":
    main()
