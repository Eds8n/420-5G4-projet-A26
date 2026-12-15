"""DARWIN : mutations adaptatives, avec provenance des descendants."""
import numpy as np
from evolution_001D import GeneticAlgorithm as PreviousGA, diversity


class GeneticAlgorithm(PreviousGA):
    MODES = ((20, 60, 60, 35), (100, 40, 20, 15), (70, 30, 20, 55))
    MUTATIONS = (('ultra', .001, .001), ('fine', .005, .005),
                 ('moderate', .02, .02), ('strong', .10, .08))

    def offspring(self, parents, stagnation=0):
        mode = 0 if stagnation < 30 else 1 if stagnation < 100 else 2
        children, origins = [], []
        for count, (name, rate, strength) in zip(self.MODES[mode], self.MUTATIONS):
            for _ in range(count):
                a = np.random.randint(len(parents))
                child = parents[a].copy()
                origin = name
                if rate > .005 and len(parents) > 1 and np.random.random() < .20:
                    b = np.random.choice([i for i in range(len(parents)) if i != a])
                    child = np.where(np.random.random(child.size) < .5, child, parents[b])
                    origin += '+crossover'
                children.append(self.mutate(child, rate, strength))
                origins.append(origin)
        return children, origins

    def initialize(self, champions):
        if not 1 <= len(champions) <= self.elite_count:
            raise ValueError('Il faut entre 1 et 5 champions')
        population = [g.copy() for g in champions]
        origins = ['seed'] * len(population)
        while len(population) < self.elite_count:
            population.append(self.mutate(champions[len(population) % len(champions)], .005, .005))
            origins.append('fine')
        children, labels = self.offspring(champions)
        return (population + children + [self.create_random_genome(champions[0].size) for _ in range(self.random_count)],
                origins + labels + ['random'] * self.random_count)

    def next_generation(self, population, scores, stagnation):
        indices = np.argsort(scores)[::-1]
        parents, seen = [], set()
        for i in indices:
            g = population[i]
            if g.tobytes() not in seen:
                parents.append(g.copy())
                seen.add(g.tobytes())
            if len(parents) == 40:
                break
        elites = [population[i].copy() for i in indices[:self.elite_count]]
        children, labels = self.offspring(parents, stagnation)
        return (elites + children + [self.create_random_genome(parents[0].size) for _ in range(self.random_count)],
                ['elite'] * len(elites) + labels + ['random'] * self.random_count)
