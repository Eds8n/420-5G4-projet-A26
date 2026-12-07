
import numpy as np


class GeneticAlgorithm:

    def __init__(
        self,
        population_size=100,
        mutation_rate=0.10,
        mutation_strength=0.1,
        elite_count=5,
        random_rate=0.10
    ):

        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.elite_count = elite_count
        self.random_rate = random_rate

    def select(self, population, scores):

        indices = np.argsort(scores)[::-1]

        parent_count = max(
            2, int(self.population_size * 0.2)
        )

        return [
            population[i].copy()
            for i in indices[:parent_count]
        ]

    def crossover(self, parent_a, parent_b):

        mask = np.random.rand(len(parent_a)) < 0.5

        return np.where(mask, parent_a, parent_b)

    def mutate(self, genome):

        genome = genome.copy()

        mask = (
            np.random.rand(len(genome))
            < self.mutation_rate
        )

        genome[mask] += np.random.normal(
            0,
            self.mutation_strength,
            size=np.sum(mask)
        )

        return genome

    def create_random_genome(self, genome_size):

        return np.random.randn(genome_size) * 0.05

    def next_generation(self, population, scores):

        parents = self.select(population, scores)

        genome_size = len(population[0])

        random_count = int(
            self.population_size * self.random_rate
        )

        # Conservation des meilleurs individus
        new_population = [
            parent.copy()
            for parent in parents[:self.elite_count]
        ]

        # Création des descendants
        while len(new_population) < (
            self.population_size - random_count
        ):

            a, b = np.random.choice(
                len(parents),
                size=2,
                replace=False
            )

            child = self.crossover(
                parents[a],
                parents[b]
            )

            child = self.mutate(child)

            new_population.append(child)

        # Introduction de nouveaux individus
        for _ in range(random_count):

            new_population.append(
                self.create_random_genome(genome_size)
            )

        return new_population
