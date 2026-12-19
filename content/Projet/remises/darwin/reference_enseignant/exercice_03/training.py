import argparse
import csv
from pathlib import Path
import numpy as np
from neural_network import NeuralNetwork
from evolution import GeneticAlgorithm


def calculate_fitness(duration, distance, terminated):
    # Objectif pédagogique : privilégier la survie.
    return 100 * duration + 50 * distance - 50 * int(terminated)


def evaluate(env, brain, genome, max_steps=667):
    brain.set_genome(genome)
    observation, _ = env.reset(seed=42)
    initial_x = float(env.unwrapped.data.qpos[0])
    low, high = env.action_space.low, env.action_space.high
    for step in range(1, max_steps + 1):
        output = brain.forward(observation)
        action = low + (output + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    duration = step * env.unwrapped.dt
    distance = float(env.unwrapped.data.qpos[0]) - initial_x
    return calculate_fitness(duration, distance, terminated), duration, distance


def main():
    import gymnasium as gym
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--population', type=int, default=30)
    parser.add_argument('--mutation-rate', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--genome', type=Path)
    parser.add_argument('--output', type=Path, default=Path('resultats'))
    args = parser.parse_args()
    if args.generations < 1 or args.population < 10 or not 0 <= args.mutation_rate <= 1:
        parser.error('generations >= 1, population >= 10, mutation-rate entre 0 et 1')
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    env = gym.make('Humanoid-v5')
    try:
        brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
        ga = GeneticAlgorithm(population_size=args.population, mutation_rate=args.mutation_rate,
                              mutation_strength=.03, elite_count=2)
        population = [brain.get_genome()]
        if args.genome:
            seed = np.load(args.genome, allow_pickle=False)
            brain.set_genome(seed)
            population = [seed.copy()] + [ga.mutate(seed) for _ in range(args.population-1)]
        else:
            population += [ga.create_random_genome(population[0].size) for _ in range(args.population-1)]
        with (args.output / 'scores.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['generation','fitness','fitness_moyenne','survie_s','distance_m'])
            for generation in range(1, args.generations+1):
                results = np.array([evaluate(env, brain, genome) for genome in population])
                scores = results[:,0]
                best = int(np.argmax(scores))
                score, duration, distance = results[best]
                np.save(args.output / f'generation_{generation:03d}.npy', population[best])
                writer.writerow([generation,score,scores.mean(),duration,distance]); f.flush()
                print(f'G{generation:03d} | fitness {score:.2f} | moyenne {scores.mean():.2f} | survie {duration:.3f}s | distance {distance:.3f}m', flush=True)
                if generation < args.generations:
                    population = ga.next_generation(population, scores)
    finally:
        env.close()

if __name__ == '__main__':
    main()
