"""Rejoue des genomes sans apprentissage et exporte les mesures par pas."""
import argparse
import csv
from pathlib import Path
import numpy as np
import gymnasium as gym
from training_foundation_001C import evaluate, FIELDS, NeuralNetwork, BASE_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('generations', nargs='+', type=int)
    parser.add_argument('--experience', default='foundation_001B')
    args = parser.parse_args()
    directory = BASE_DIR / args.experience
    output = directory / 'diagnostics_001C'
    env = gym.make('Humanoid-v5')
    brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
    try:
        output.mkdir(parents=True, exist_ok=True)
        for generation in args.generations:
            genome = np.load(directory / f'generation_{generation:03d}.npy')
            trace = []
            result = dict(zip(FIELDS, evaluate(env, brain, genome, trace=trace)))
            path = output / f'generation_{generation:03d}.csv'
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(trace[0]))
                writer.writeheader()
                writer.writerows(trace)
            print(f'G{generation}: survie {result["duration"]:.3f}s | stable continu {result["longest_stable"]:.3f}s | ancienne fitness {result["baseline_fitness"]:.2f} | nouvelle fitness {result["fitness"]:.2f}')
            for name in ('abdomen_y_deg', 'abdomen_x_deg', 'abdomen_z_deg'):
                values = np.array([row[name] for row in trace])
                print(f'  {name}: min {values.min():.1f}, max {values.max():.1f}, RMS {np.sqrt(np.mean(values**2)):.1f}')
            print(f'  Bassin moyen {result["mean_pelvis_tilt_deg"]:.2f} deg | Cout COM {result["com_outside_cost"]:.3f} | Appui porteur {result["support_time"]:.3f}s')
            print(f'  Fitness 001B {result["fitness_001B"]:.2f} | Vitesse COM XY {result["mean_com_speed"]:.3f} m/s')
            distances = np.array([row['com_outside_m'] for row in trace])
            valid = np.isfinite(distances)
            if valid.any():
                print(f'  COM hors appui: distance moyenne {distances[valid].mean():.3f} m, max {distances[valid].max():.3f} m')
            print(f'  CSV: {path}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
