import numpy as np


class GeneticAlgorithm:

    def __init__(
        self,
        population_size=30,
        mutation_rate=0.05,
        mutation_strength=0.1,
        elite_count=2
    ):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.elite_count = elite_count

    def select(self, population, scores):
        # Trier les individus selon leurs performances
        indices = np.argsort(scores)[::-1]

        parent_count = max(
            2, int(self.population_size * 0.2)
        )

        return [
            population[i].copy()
            for i in indices[:parent_count]
        ]

    def crossover(self, parent_a, parent_b):
        # Chaque gène provient de l'un des deux parents
        mask = np.random.rand(len(parent_a)) < 0.5

        child = np.where(mask, parent_a, parent_b)

        return child

    def mutate(self, genome):
        genome = genome.copy()

        # Déterminer quels gènes seront modifiés
        mask = (
            np.random.rand(len(genome))
            < self.mutation_rate
        )

        # Introduire des variations aléatoires
        genome[mask] += np.random.normal(
            0,
            self.mutation_strength,
            size=np.sum(mask)
        )

        return genome

    def next_generation(self, population, scores):

        parents = self.select(population, scores)

        # Conserver les meilleurs individus
        new_population = [
            parent.copy()
            for parent in parents[:self.elite_count]
        ]

        while len(new_population) < self.population_size:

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

        return new_population
