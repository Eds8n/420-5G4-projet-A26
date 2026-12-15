"""DARWIN: exploration genetique a plusieurs echelles."""
import numpy as np


class GeneticAlgorithm:
    GROUPS = ((80, .005, .005), (60, .02, .02), (35, .10, .08))
    population_size = 200
    elite_count = 5
    random_count = 20

    def mutate(self, genome, rate, strength):
        child = genome.copy()
        mask = np.random.random(child.size) < rate
        child[mask] += np.random.normal(0, strength, int(mask.sum()))
        return child

    def create_random_genome(self, size):
        return np.random.normal(0, .05, size)

    def offspring(self, parents):
        children = []
        for count, rate, strength in self.GROUPS:
            for _ in range(count):
                a = np.random.randint(len(parents))
                child = parents[a].copy()
                # Les mutations fines preservent la coordination du parent.
                if rate > .005 and len(parents) > 1 and np.random.random() < .20:
                    b = np.random.choice([i for i in range(len(parents)) if i != a])
                    child = np.where(np.random.random(child.size) < .5, child, parents[b])
                children.append(self.mutate(child, rate, strength))
        return children

    def initialize(self, champions):
        if not 1 <= len(champions) <= self.elite_count:
            raise ValueError('Il faut entre 1 et 5 champions')
        population = [g.copy() for g in champions]
        while len(population) < self.elite_count:
            population.append(self.mutate(champions[len(population) % len(champions)], .005, .005))
        population += self.offspring(champions)
        population += [self.create_random_genome(champions[0].size) for _ in range(self.random_count)]
        return population

    def next_generation(self, population, scores):
        indices = np.argsort(scores)[::-1]
        # Evite que des copies identiques occupent tous les rangs de selection.
        parents, seen = [], set()
        for i in indices:
            g = population[i]
            key = g.tobytes()
            if key not in seen:
                parents.append(g.copy())
                seen.add(key)
            if len(parents) == 40:
                break
        elites = [population[i].copy() for i in indices[:self.elite_count]]
        return elites + self.offspring(parents) + [self.create_random_genome(parents[0].size) for _ in range(self.random_count)]


def diversity(population):
    a = np.asarray(population)
    return float(a.std(axis=0).mean()), int(np.unique(a, axis=0).shape[0])
