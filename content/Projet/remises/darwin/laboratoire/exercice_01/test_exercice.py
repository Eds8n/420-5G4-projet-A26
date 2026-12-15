from evolution import GeneticAlgorithm
import numpy as np
np.random.seed(42)
g=GeneticAlgorithm(population_size=10,elite_count=2)
p=[np.full(12,float(i)) for i in range(10)]
s=np.arange(10)
assert np.array_equal(g.select_parents(p,s)[0],p[9])
c=g.crossover(p[0],p[1]); assert np.isin(c,[0,1]).all()
g.mutation_rate=0; assert np.array_equal(g.mutate(p[0]),p[0])
g.mutation_rate=1; assert not np.array_equal(g.mutate(p[0]),p[0]); assert np.all(p[0]==0)
n=g.next_generation(p,s); assert len(n)==10 and np.array_equal(n[0],p[9]) and np.array_equal(n[1],p[8])

print("Tests réussis")
