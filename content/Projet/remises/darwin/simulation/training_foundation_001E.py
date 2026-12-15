"""DARWIN Foundation 001E: meme fitness 001C, reproduction adaptative."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
import csv
import multiprocessing as mp
import time
import gymnasium as gym
import numpy as np
from neural_network import NeuralNetwork
from training_foundation_001C import (evaluate, evaluate_worker, init_worker,
                                      BASE_DIR, SEED, POPULATION_SIZE, FIELDS)
from evolution_001E import GeneticAlgorithm, diversity

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--experience', default='foundation_001E')
    parser.add_argument('--seed-genome', action='append', help='Genome relatif a experiences; option repetable')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.generations, args.workers) < 1:
        parser.error('generations et workers doivent etre positifs')
    directory = BASE_DIR / args.experience
    checkpoint = directory / 'checkpoint.npz'
    history = directory / 'history.csv'
    if args.resume and not checkpoint.is_file():
        parser.error('checkpoint introuvable')
    if not args.resume and directory.exists():
        parser.error('experience existante: utiliser --resume ou un autre nom')
    np.random.seed(SEED)
    env = gym.make('Humanoid-v5')
    brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
    ga = GeneticAlgorithm()
    pool = None
    try:
        if args.resume:
            with np.load(checkpoint) as state:
                population = [g.copy() for g in state['population']]
                origins = state['origins'].tolist()
                record = float(state['record'])
                stagnation = int(state['stagnation'])
                # Supprime une eventuelle ligne ecrite avant un checkpoint interrompu.
                with history.open(newline='') as f:
                    rows = list(csv.reader(f))
                rows = [rows[0]] + [row for row in rows[1:] if int(row[0]) <= int(state['generation'])]
                tmp_history = directory / 'history.tmp.csv'
                with tmp_history.open('w', newline='') as f:
                    csv.writer(f).writerows(rows)
                tmp_history.replace(history)
                start = int(state['generation']) + 1
                np.random.set_state(('MT19937', state['rng_keys'], int(state['rng_pos']),
                                     int(state['rng_gauss']), float(state['rng_cached'])))
        else:
            paths = args.seed_genome or ['foundation_001D/generation_236.npy']
            champions = []
            for name in paths:
                path = BASE_DIR / name
                if not path.is_file():
                    parser.error(f'genome introuvable: {path}')
                champion = np.load(path, allow_pickle=False)
                brain.set_genome(champion)
                if champion.ndim != 1 or not np.all(np.isfinite(champion)):
                    parser.error(f'genome invalide: {path}')
                champions.append(champion)
            population, origins = ga.initialize(champions)
            record = -np.inf
            stagnation = 0
            directory.mkdir(parents=True)
            with history.open('w', newline='') as f:
                csv.writer(f).writerow(('generation', 'average_score', *FIELDS, 'diversity', 'unique_genomes', 'median_score', 'p90_score', 'stagnation', 'best_origin', 'new_record', 'record_origin'))
            start = 1
        if args.workers > 1:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=init_worker)
        start_time = time.monotonic()
        print(f'Foundation 001E | Population {POPULATION_SIZE} | Workers {args.workers}')
        for generation in range(start, args.generations + 1):
            results = (pool.map(evaluate_worker, population, chunksize=1) if pool
                       else [evaluate(env, brain, g) for g in population])
            scores = np.array([r[0] for r in results])
            if not np.all(np.isfinite(scores)):
                raise RuntimeError('fitness non finie')
            best = int(np.argmax(scores))
            r = results[best]
            np.save(directory / f'generation_{generation:03d}.npy', population[best])
            eligible = [i for i, result in enumerate(results) if result[-1]]
            if eligible:
                winner = max(eligible, key=lambda i: scores[i])
                np.save(directory / 'standing_validated.npy', population[winner])
            spread, unique = diversity(population)
            median, p90 = np.percentile(scores, [50, 90])
            best_origin = origins[best]
            new_record = bool(scores[best] > record)
            if new_record:
                record = float(scores[best])
                stagnation = 0
            else:
                stagnation += 1
            population, origins = ga.next_generation(population, scores, stagnation)
            with history.open('a', newline='') as f:
                csv.writer(f).writerow((generation, float(scores.mean()), *r, spread, unique, median, p90, stagnation, best_origin, new_record, best_origin if new_record else ''))
            rng = np.random.get_state()
            tmp = directory / 'checkpoint.tmp.npz'
            np.savez(tmp, population=np.array(population), generation=generation,
                     origins=np.array(origins), record=record, stagnation=stagnation,
                     rng_keys=rng[1], rng_pos=rng[2], rng_gauss=rng[3], rng_cached=rng[4])
            tmp.replace(checkpoint)
            print(f'Gen {generation:04d} | Fitness {r[0]:.2f} | Survie {r[1]:.2f}s '
                  f'| Stable {r[2]:.2f}s | Stable continu {r[3]:.2f}s '
                  f'| Torse {r[4]:.1f} deg | Deux appuis {r[8]:.2f}s '
                  f'| Dos {r[10]:.2f} | Vitesse dos {r[11]:.2f} | Ancienne fitness {r[12]:.2f} '
                  f'| COM cout {r[14]:.2f} | Bassin {r[16]:.1f} deg | Appui porteur {r[17]:.2f}s '
                  f'| Diversite {spread:.6f} | Uniques {unique} | Mediane {median:.2f} | P90 {p90:.2f} '
                  f'| Stagnation {stagnation} | Origine {best_origin} | Record {new_record} '
                  f'| Fitness 001B {r[13]:.2f} | Valides {len(eligible)} | Temps {time.monotonic()-start_time:.1f}s', flush=True)
            if eligible:
                print('Objectif atteint sur seed 42; verifier le replay et autres seeds.', flush=True)
                break
    except KeyboardInterrupt:
        print('Interruption: dernier checkpoint termine conserve, si disponible.')
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        env.close()


if __name__ == '__main__':
    main()
