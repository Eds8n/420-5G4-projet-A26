import training_011 as sim

import numpy as np
import cma
import argparse
import multiprocessing as mp
import pickle
import csv
import time

from pathlib import Path

POPULATION_SIZE = 100
SIGMA = 0.003
SEED = 42

BASE_DIR = Path(__file__).parent / "experiences"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--experience", default="experience_013")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.generations < 1 or args.workers < 1:
        raise ValueError("Parametres invalides")

    save_dir = BASE_DIR / args.experience
    checkpoint = save_dir / "checkpoint.pkl"
    history_file = save_dir / "history.csv"

    if save_dir.exists() and not args.resume:
        raise RuntimeError("Experience existante. Utiliser --resume.")

    save_dir.mkdir(parents=True, exist_ok=True)

    print("=== DARWIN 013 - ADAPTIVE EVOLUTION ===")
    print("Optimiseur : CMA-ES diagonal")

    with mp.get_context("spawn").Pool(
        processes=args.workers,
        initializer=sim.init_worker
    ) as pool:

        if args.resume:

            with open(checkpoint, "rb") as f:
                state = pickle.load(f)

            es = pickle.loads(state["optimizer"])
            best_genome = state["best_genome"]
            best_result = state["best_result"]
            start_generation = state["generation"] + 1
            stagnation = state["stagnation"]

            print(f"Reprise a la generation {start_generation}")

        else:

            best_genome = np.load(
                BASE_DIR / "experience_012" / "generation_100.npy"
            )

            best_result = pool.map(
                sim.evaluate_worker,
                [best_genome]
            )[0]

            es = cma.CMAEvolutionStrategy(
                best_genome,
                SIGMA,
                {
                    "popsize": POPULATION_SIZE,
                    "CMA_diagonal": True,
                    "seed": SEED,
                    "verbose": -9,
                    "maxiter": 100000
                }
            )

            start_generation = 1
            stagnation = 0

            with open(history_file, "w", newline="") as f:
                csv.writer(f).writerow([
                    "generation",
                    "best_score",
                    "average_score",
                    "candidate_best",
                    "distance",
                    "duration",
                    "speed",
                    "sigma",
                    "memory_connections"
                ])

        print(f"Genome : {len(best_genome)} parametres")
        print(f"Fitness initiale : {best_result[0]:.2f}")

        start_time = time.time()

        for generation in range(
            start_generation,
            args.generations + 1
        ):

            # Generation des nouveaux candidats
            population = es.ask()

            # Evaluation parallele dans MuJoCo
            results = pool.map(
                sim.evaluate_worker,
                population,
                chunksize=1
            )

            scores = np.array([
                result[0] for result in results
            ])

            # CMA-ES minimise : inversion de la fitness
            es.tell(population, (-scores).tolist())

            best_index = int(np.argmax(scores))
            candidate_best = float(scores[best_index])

            if candidate_best > best_result[0]:

                best_genome = np.array(
                    population[best_index]
                ).copy()

                best_result = results[best_index]
                stagnation = 0

            else:
                stagnation += 1

            score, distance, duration, speed, _, _ = best_result

            memory_connections = int(
                np.count_nonzero(best_genome[-256:])
            )

            np.save(
                save_dir / f"generation_{generation:03d}.npy",
                best_genome
            )

            with open(history_file, "a", newline="") as f:
                csv.writer(f).writerow([
                    generation,
                    score,
                    float(scores.mean()),
                    candidate_best,
                    distance,
                    duration,
                    speed,
                    es.sigma,
                    memory_connections
                ])

            state = {
                "optimizer": es.pickle_dumps(),
                "best_genome": best_genome,
                "best_result": best_result,
                "generation": generation,
                "stagnation": stagnation
            }

            temporary = checkpoint.with_suffix(".tmp")

            with open(temporary, "wb") as f:
                pickle.dump(state, f)

            temporary.replace(checkpoint)

            elapsed = time.time() - start_time

            average_time = elapsed / (
                generation - start_generation + 1
            )

            remaining = (
                args.generations - generation
            ) * average_time / 60

            print(
                f"Gen. {generation:04d} | "
                f"Record : {score:.2f} | "
                f"Candidat : {candidate_best:.2f} | "
                f"Moyenne : {scores.mean():.2f} | "
                f"Duree : {duration:.2f}s | "
                f"Sigma : {es.sigma:.6f} | "
                f"Memoire : {memory_connections}/256 | "
                f"Stagnation : {stagnation} | "
                f"Restant : {remaining:.1f} min"
            )

            if es.stop():
                print("Arret CMA-ES :", es.stop())
                break


if __name__ == "__main__":
    main()
