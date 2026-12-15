import numpy as np


class GeneticAlgorithm:

    def __init__(
        self,
        population_size=100,
        mutation_rate=0.02,
        mutation_strength=0.02,
        elite_count=5,
        random_rate=0.10,
        crossover_rate=0.20
    ):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.elite_count = elite_count
        self.random_rate = random_rate
        self.crossover_rate = crossover_rate

    def select_parents(self, population, scores):

        # TODO : Sélectionner les 20 % meilleurs parents, au moins deux.
        raise NotImplementedError("À compléter")

    def crossover(self, parent_a, parent_b):

        # TODO : Combiner deux génomes sans les modifier.
        raise NotImplementedError("À compléter")

    def mutate(self, genome):

        # TODO : Copier puis modifier les gènes sélectionnés.
        raise NotImplementedError("À compléter")

    def create_random_genome(self, genome_size):

        return np.random.randn(genome_size) * 0.05

    def next_generation(self, population, scores):

        # TODO : Conserver les élites, produire les descendants et les nouveaux individus aléatoires.
        raise NotImplementedError("À compléter")
