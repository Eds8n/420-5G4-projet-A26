import training_011 as sim

import neat
import numpy as np
import gymnasium as gym

import argparse
import pickle
import random
import csv
import time

from pathlib import Path

BASE_DIR = Path(__file__).parent
SEED = 42

worker_env = None


class NeuroBrain:

    def __init__(self, config):
        self.config = config
        self.network = None

    def set_genome(self, genome):
        self.network = neat.nn.FeedForwardNetwork.create(
            genome,
            self.config
        )

    def reset_memory(self):
        pass

    def forward(self, observation):
        observation = np.tanh(observation)

        return np.asarray(
            self.network.activate(observation),
            dtype=float
        )


def evaluate_genome(genome, config):

    global worker_env

    if worker_env is None:
        worker_env = gym.make("Humanoid-v5")

    brain = NeuroBrain(config)

    result = sim.evaluate(
        worker_env,
        brain,
        genome
    )

    return float(result[0])


class DarwinReporter(neat.reporting.BaseReporter):

    def __init__(self, save_dir, start_generation=0):

        self.save_dir = save_dir
        self.generation = start_generation
        self.best_score = float("-inf")
        self.start_time = time.time()

        self.history = save_dir / "history.csv"

        if not self.history.exists():

            with open(self.history, "w", newline="") as f:
                csv.writer(f).writerow([
                    "generation",
                    "best_score",
                    "average_score",
                    "hidden_nodes",
                    "enabled_connections",
                    "species"
                ])

        best_file = save_dir / "best_genome.pkl"

        if best_file.exists():

            with open(best_file, "rb") as f:
                previous_best = pickle.load(f)

            self.best_score = previous_best.fitness

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(
        self,
        config,
        population,
        species,
        best_genome
    ):

        scores = [
            genome.fitness
            for genome in population.values()
        ]

        hidden_nodes = sum(
            node not in config.genome_config.output_keys
            for node in best_genome.nodes
        )

        enabled_connections = sum(
            connection.enabled
            for connection in best_genome.connections.values()
        )

        species_count = len(species.species)

        if best_genome.fitness > self.best_score:

            self.best_score = best_genome.fitness

            with open(
                self.save_dir / "best_genome.pkl",
                "wb"
            ) as f:
                pickle.dump(best_genome, f)

        generation = self.generation + 1

        with open(
            self.save_dir / f"generation_{generation:03d}.pkl",
            "wb"
        ) as f:
            pickle.dump(best_genome, f)

        with open(self.history, "a", newline="") as f:

            csv.writer(f).writerow([
                generation,
                best_genome.fitness,
                np.mean(scores),
                hidden_nodes,
                enabled_connections,
                species_count
            ])

        elapsed = time.time() - self.start_time

        print(
            f"Gen. {generation:04d} | "
            f"Fitness : {best_genome.fitness:.2f} | "
            f"Record : {self.best_score:.2f} | "
            f"Moyenne : {np.mean(scores):.2f} | "
            f"Neurones : {hidden_nodes} | "
            f"Connexions : {enabled_connections} | "
            f"Especes : {species_count} | "
            f"Temps : {elapsed:.1f}s"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--generations",
        type=int,
        default=100
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=6
    )

    parser.add_argument(
        "--experience",
        default="experience_014"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None
    )

    args = parser.parse_args()

    if args.generations < 1 or args.workers < 1:
        raise ValueError("Parametres invalides")

    random.seed(SEED)
    np.random.seed(SEED)

    save_dir = (
        BASE_DIR / "experiences" / args.experience
    )

    if save_dir.exists() and not args.resume:
        raise RuntimeError(
            "Experience existante. Utiliser --resume."
        )

    save_dir.mkdir(parents=True, exist_ok=True)

    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(BASE_DIR / "config_014.ini")
    )

    env = gym.make("Humanoid-v5")

    input_size = env.observation_space.shape[0]
    output_size = env.action_space.shape[0]

    env.close()

    if input_size != config.genome_config.num_inputs:
        raise ValueError(
            f"MuJoCo utilise {input_size} entrees. "
            "Corriger num_inputs dans config_014.ini."
        )

    if output_size != config.genome_config.num_outputs:
        raise ValueError(
            f"MuJoCo utilise {output_size} sorties."
        )

    if args.resume:

        population = neat.Checkpointer.restore_checkpoint(
            args.resume
        )

        config = population.config

    else:

        population = neat.Population(config)

    population.add_reporter(
        DarwinReporter(
            save_dir,
            population.generation
        )
    )

    population.add_reporter(
        neat.Checkpointer(
            generation_interval=1,
            time_interval_seconds=None,
            filename_prefix=str(
                save_dir / "checkpoint-"
            )
        )
    )

    print("=== DARWIN 014 - GENESIS ===")
    print("Algorithme : NEAT")
    print(f"Population : {config.pop_size}")
    print(f"Entrees : {input_size}")
    print(f"Sorties : {output_size}")
    print(f"Processus : {args.workers}")

    evaluator = neat.ParallelEvaluator(
        args.workers,
        evaluate_genome
    )

    try:

        population.run(
            evaluator.evaluate,
            args.generations
        )

    except KeyboardInterrupt:

        print("Entrainement interrompu.")


if __name__ == "__main__":
    main()
