
import gymnasium as gym
import numpy as np

from neural_network import NeuralNetwork


def main():

    env = gym.make(
        "Humanoid-v5",
        render_mode="human"
    )

    observation, info = env.reset()

    brain = NeuralNetwork(
        input_size=env.observation_space.shape[0],
        output_size=env.action_space.shape[0]
    )

    print("DARWIN - Réseau neuronal initialisé")
    print("Entrées :", brain.input_size)
    print("Sorties :", brain.output_size)
    print("Taille du génome :", len(brain.get_genome()))

    episode = 1
    score = 0
    steps = 0

    try:
        while True:

            # Le cerveau décide des mouvements
            output = brain.forward(observation)

            # Adapter les sorties aux limites des moteurs
            low = env.action_space.low
            high = env.action_space.high

            action = low + (output + 1) * (high - low) / 2
            action = np.clip(action, low, high)

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            score += reward
            steps += 1

            if terminated or truncated:

                print(
                    f"Essai {episode} | "
                    f"Score : {score:.2f} | "
                    f"Étapes : {steps}"
                )

                observation, info = env.reset()

                episode += 1
                score = 0
                steps = 0

    except KeyboardInterrupt:
        print("\nArrêt de DARWIN")

    finally:
        env.close()


if __name__ == "__main__":
    main()
