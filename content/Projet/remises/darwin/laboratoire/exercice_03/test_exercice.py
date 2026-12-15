from training import calculate_fitness, evaluate
from neural_network import NeuralNetwork
import gymnasium as gym
assert calculate_fitness(4,1,False)>calculate_fitness(2,1,False)
assert calculate_fitness(4,2,False)>calculate_fitness(4,1,False)
assert calculate_fitness(4,1,False)>calculate_fitness(4,1,True)
env=gym.make('Humanoid-v5')
try:
    b=NeuralNetwork(348,17)
    score,duration,distance=evaluate(env,b,b.get_genome(),max_steps=10)
    assert 0<duration<=10*env.unwrapped.dt+1e-9
finally: env.close()

print("Tests réussis")
