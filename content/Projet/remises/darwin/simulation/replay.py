import gymnasium as gym
import numpy as np
import argparse
from pathlib import Path

from neural_network import NeuralNetwork


BASE_DIR = Path(__file__).parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("generation", type=int)
    parser.add_argument("--experience", default=None)

    args = parser.parse_args()

    if args.experience:
        directory = BASE_DIR / "experiences" / args.experience
    else:
        directory = BASE_DIR / "generations"

    path = directory / f"generation_{args.generation:03d}.npy"

    if not path.exists():
        print(f"Fichier introuvable : {path}")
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

            initial_x = float(env.unwrapped.data.qpos[0])

            score = 0
            steps = 0

            for _ in range(500):

                output = brain.forward(observation)

                low = env.action_space.low
                high = env.action_space.high

                action = low + (output + 1) * (high - low) / 2

                observation, reward, terminated, truncated, info = (
                    env.step(action)
                )

                score += reward
                steps += 1

                if terminated or truncated:
                    break

            distance = float(env.unwrapped.data.qpos[0]) - initial_x
            duration = steps * env.unwrapped.dt
            speed = distance / duration if duration > 0 else 0

            print(
                f"Score : {score:.2f} | "
                f"Étapes : {steps} | "
                f"Distance : {distance:.2f} m | "
                f"Durée : {duration:.2f} s | "
                f"Vitesse : {speed:.2f} m/s"
            )

    except KeyboardInterrupt:
        print("\nFin de la visualisation")

    finally:
        env.close()


if __name__ == "__main__":
    main()
