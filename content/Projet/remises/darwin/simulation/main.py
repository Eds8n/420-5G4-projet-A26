import gymnasium as gym


def main():
    # Création de l'environnement physique 3D
    env = gym.make(
        "Humanoid-v5",
        render_mode="human"
    )

    observation, info = env.reset()

    print("DARWIN - Simulation initialisée")
    print("Observations :", env.observation_space.shape)
    print("Actions :", env.action_space.shape)

    try:
        while True:
            # Générer des mouvements aléatoires
            action = env.action_space.sample()

            # Exécuter les mouvements
            observation, reward, terminated, truncated, info = env.step(action)

            # Réinitialiser après une chute ou une fin de simulation
            if terminated or truncated:
                observation, info = env.reset()

    except KeyboardInterrupt:
        print("\nArrêt de DARWIN")

    finally:
        env.close()


if __name__ == "__main__":
    main()