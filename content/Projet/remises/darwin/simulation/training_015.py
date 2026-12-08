import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import gymnasium as gym
import numpy as np
import argparse
import csv
import time
from pathlib import Path

from neural_network import NeuralNetwork
from evolution_007 import GeneticAlgorithm


POPULATION_SIZE = 100
MAX_STEPS = 500
SEED = 42

BASE_DIR = Path(__file__).parent / "experiences"


def foot_contact(data, foot_id, floor_id):

    for contact in data.contact:

        if (
            contact.geom1 == foot_id
            and contact.geom2 == floor_id
        ) or (
            contact.geom2 == foot_id
            and contact.geom1 == floor_id
        ):
            return True

    return False


def evaluate(env, brain, genome):
    brain.set_genome(genome)
    observation, _ = env.reset(seed=SEED)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = env.unwrapped.dt
    torso = model.body("torso").id
    floor = model.geom("floor").id
    feet = ("left", "right")
    bodies = {f: model.body(f + "_foot").id for f in feet}
    geoms = {f: model.geom(f + "_foot").id for f in feet}
    knees = {f: int(model.joint(f + "_knee").qposadr[0]) for f in feet}
    initial_x = float(data.qpos[0])
    previous_xy = data.qpos[:2].copy()
    positions = {f: data.xpos[bodies[f]].copy() for f in feet}
    contacts = {f: foot_contact(data, geoms[f], floor) for f in feet}
    takeoff = {f: None for f in feet}
    air_time = dict.fromkeys(feet, 0.0)
    clearance = dict.fromkeys(feet, 0.0)
    energy = upright_score = foot_sliding = lateral_path = 0.0
    torso_tilt = torso_rotation = support_error = unsupported_time = 0.0
    single_support_progress = knee_reward = single_support_time = 0.0
    knee_peak = dict.fromkeys(feet, 0.0)
    alternating_steps = steps = 0
    last_foot = None
    terminated = False
    low, high = env.action_space.low, env.action_space.high

    for _ in range(MAX_STEPS):
        output = brain.forward(observation)
        action = low + (output + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)
        steps += 1
        energy += np.sum(np.square(action))
        rotation = data.xmat[torso].reshape(3, 3)
        upright = float(rotation[2, 2])
        upright_score += max(0, upright) * dt
        torso_tilt += (1 - upright) * dt
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        torso_rotation += abs(yaw) * dt
        xy = data.qpos[:2].copy()
        movement = xy - previous_xy
        lateral_path += abs(movement[1])
        previous_xy = xy
        new_positions = {f: data.xpos[bodies[f]].copy() for f in feet}
        new_contacts = {f: foot_contact(data, geoms[f], floor) for f in feet}
        supporting = [f for f in feet if new_contacts[f]]
        if len(supporting) == 1:
            single_support_time += dt
            foot = supporting[0]
            com = data.subtree_com[torso][:2]
            error = np.linalg.norm(com - new_positions[foot][:2])
            support_error += max(0, error - 0.18) * dt
            single_support_progress += movement[0] * max(0, upright)
        elif not supporting:
            unsupported_time += dt

        for foot in feet:
            other = "right" if foot == "left" else "left"
            knee_angle = max(0.0, -np.degrees(data.qpos[knees[foot]]))
            knee_peak[foot] = max(knee_peak[foot], knee_angle)
            if contacts[foot] and new_contacts[foot]:
                foot_sliding += np.linalg.norm(new_positions[foot][:2] - positions[foot][:2])
            if contacts[foot] and not new_contacts[foot]:
                takeoff[foot] = positions[foot].copy()
                air_time[foot] = clearance[foot] = 0.0
            if not new_contacts[foot] and takeoff[foot] is not None:
                air_time[foot] += dt
                clearance[foot] = max(clearance[foot], new_positions[foot][2] - takeoff[foot][2])
                flexion = np.clip((knee_angle - 10) / 35, 0.0, 1.0)
                forward = new_positions[foot][0] - positions[foot][0]
                if new_contacts[other] and upright > 0.8 and not terminated:
                    knee_reward += flexion * max(0, forward)
            if new_contacts[foot] and not contacts[foot]:
                if takeoff[foot] is not None:
                    forward = new_positions[foot][0] - takeoff[foot][0]
                    valid = (forward >= 0.08 and air_time[foot] >= 0.06
                             and clearance[foot] >= 0.02 and upright > 0.8
                             and new_contacts[other] and not terminated)
                    if valid and foot != last_foot:
                        alternating_steps += 1
                        last_foot = foot
                takeoff[foot] = None
        positions, contacts = new_positions, new_contacts
        if terminated or truncated:
            break

    distance = float(data.qpos[0]) - initial_x
    duration = steps * dt
    speed = distance / duration if duration else 0.0
    fitness = (500 * distance + 150 * duration + 50 * upright_score
               + 40 * alternating_steps + 150 * single_support_progress
               + 200 * knee_reward - 300 * foot_sliding - 350 * lateral_path
               - 200 * torso_tilt - 100 * torso_rotation - 150 * support_error
               - 100 * unsupported_time - 0.1 * energy - (200 if terminated else 0))
    return (fitness, distance, duration, speed, alternating_steps, foot_sliding,
            lateral_path, knee_peak["left"], knee_peak["right"],
            single_support_time, knee_reward)


worker_env = None
worker_brain = None


def init_worker():
    global worker_env, worker_brain

    worker_env = gym.make("Humanoid-v5")

    worker_brain = NeuralNetwork(
        worker_env.observation_space.shape[0],
        worker_env.action_space.shape[0]
    )


def evaluate_worker(genome):
    return evaluate(worker_env, worker_brain, genome)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--generations",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--experience",
        default="experience_015"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=6
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers doit être supérieur à 0")

    np.random.seed(SEED)

    save_dir = BASE_DIR / args.experience

    if save_dir.exists() and not args.resume:

        print("Cette expérience existe déjà.")
        print("Utilisez --resume pour continuer.")

        return

    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = save_dir / "checkpoint.npz"
    history_file = save_dir / "history.csv"

    env = gym.make("Humanoid-v5")

    input_size = env.observation_space.shape[0]
    output_size = env.action_space.shape[0]

    brain = NeuralNetwork(input_size, output_size)

    ga = GeneticAlgorithm(
        population_size=POPULATION_SIZE
    )

    start_generation = 1

    if args.resume:

        if not checkpoint.exists():

            print("Aucune sauvegarde disponible.")
            env.close()
            return

        with np.load(checkpoint) as data:

            population = [
                genome.copy()
                for genome in data["population"]
            ]

            start_generation = int(data["generation"]) + 1
            np.random.set_state(("MT19937", data["rng_keys"], int(data["rng_pos"]), int(data["rng_gauss"]), float(data["rng_cached"])))

        print(f"Reprise à la génération {start_generation}")

    else:

        # Réutilisation des champions de l'expérience 008
        previous_dir = BASE_DIR / "experience_008_ecole_2000"

        champions = [
            np.load(previous_dir / "generation_143.npy"),
            np.load(previous_dir / "generation_367.npy"),
            np.load(previous_dir / "generation_692.npy"),
            np.load(previous_dir / "generation_1118.npy")
        ]

        population = [
            genome.copy()
            for genome in champions
        ]

        # Variations des anciens champions
        while len(population) < 70:

            champion = champions[
                np.random.randint(len(champions))
            ]

            population.append(
                ga.mutate(champion)
            )

        # Nouveaux individus aléatoires
        while len(population) < POPULATION_SIZE:

            population.append(
                NeuralNetwork(
                    input_size,
                    output_size
                ).get_genome()
            )

        with open(history_file, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "generation",
                "best_score",
                "average_score",
                "distance",
                "duration",
                "speed",
                "alternating_steps",
                "foot_sliding", "lateral_path", "left_knee_peak_deg",
                "right_knee_peak_deg", "single_support_time", "knee_reward"
            ])

    start_time = time.time()

    print("=== DARWIN : EXPÉRIENCE 015 ===")
    print("Objectif : coordination, transfert du poids et flexion des genoux")

    pool = None

    print(f"Processus utilisés : {args.workers}")

    try:
        if args.workers > 1:
            pool = mp.get_context("spawn").Pool(
                processes=args.workers,
                initializer=init_worker
            )

        for generation in range(
            start_generation,
            args.generations + 1
        ):

            if pool is None:
                results = [
                    evaluate(env, brain, genome)
                    for genome in population
                ]
            else:
                results = pool.map(
                    evaluate_worker,
                    population,
                    chunksize=1
                )

            scores = [
                result[0]
                for result in results
            ]

            best_index = int(np.argmax(scores))

            (
                score,
                distance,
                duration,
                speed,
                alternating_steps,
                foot_sliding, lateral_path, left_knee, right_knee,
                single_support_time, knee_reward
            ) = results[best_index]

            average = np.mean(scores)

            np.save(
                save_dir / f"generation_{generation:03d}.npy",
                population[best_index]
            )

            with open(history_file, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow([
                    generation,
                    score,
                    average,
                    distance,
                    duration,
                    speed,
                    alternating_steps,
                    foot_sliding, lateral_path, left_knee, right_knee,
                    single_support_time, knee_reward
                ])

            population = ga.next_generation(
                population,
                scores
            )

            rng = np.random.get_state()
            np.savez(
                checkpoint,
                population=np.array(population),
                generation=generation,
                rng_keys=rng[1], rng_pos=rng[2], rng_gauss=rng[3], rng_cached=rng[4]
            )

            elapsed = time.time() - start_time

            completed = generation - start_generation + 1
            average_time = elapsed / completed
            remaining = args.generations - generation
            eta = remaining * average_time

            print(
                f"Gén. {generation:04d} | "
                f"Fitness : {score:.2f} | "
                f"Distance : {distance:.2f} m | "
                f"Durée : {duration:.2f} s | "
                f"Pas : {alternating_steps} | "
                f"Glissement : {foot_sliding:.2f} m | "
                f"Derive : {lateral_path:.2f} m | "
                f"Genoux G/D : {left_knee:.1f}/{right_knee:.1f} deg | "
                f"Appui simple : {single_support_time:.2f}s | "
                f"Temps : {elapsed:.1f}s | "
                f"Moyenne : {average_time:.2f}s/gen | "
                f"Restant : {eta / 60:.1f} min",
                flush=True
            )

    except KeyboardInterrupt:

        print("\nEntraînement interrompu.")
        print("Dernière sauvegarde conservée.")

    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

        env.close()


if __name__ == "__main__":
    main()