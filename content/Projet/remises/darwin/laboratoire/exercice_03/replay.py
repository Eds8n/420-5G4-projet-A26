import argparse
from pathlib import Path
import numpy as np
from neural_network import NeuralNetwork

if __name__ == '__main__':
    import gymnasium as gym
    p = argparse.ArgumentParser()
    p.add_argument('generation', type=int, nargs='?', default=100)
    p.add_argument('--output', type=Path, default=Path('resultats'))
    p.add_argument('--genome', type=Path)
    a = p.parse_args()
    env = gym.make('Humanoid-v5', render_mode='human')
    try:
        brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
        brain.set_genome(np.load(a.genome or a.output / f'generation_{a.generation:03d}.npy', allow_pickle=False))
        obs, _ = env.reset(seed=42)
        x = float(env.unwrapped.data.qpos[0])
        for step in range(1,668):
            action = env.action_space.low + (brain.forward(obs)+1)*(env.action_space.high-env.action_space.low)/2
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated: break
        print(f'Survie : {step*env.unwrapped.dt:.3f}s | Distance : {float(env.unwrapped.data.qpos[0])-x:.3f}m')
    finally:
        env.close()
