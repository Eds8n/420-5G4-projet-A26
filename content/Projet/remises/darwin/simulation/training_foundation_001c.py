"""DARWIN Foundation 001C: equilibre et controle du tronc."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from neural_network import NeuralNetwork
from evolution_007 import GeneticAlgorithm

POPULATION_SIZE = 200
MAX_STEPS = 500
SEED = 42
BASE_DIR = Path(__file__).parent / 'experiences'
FIELDS = ('fitness', 'duration', 'stable_time', 'longest_stable',
          'mean_tilt_deg', 'height_error', 'drift', 'angular_motion',
          'foot_contact_time', 'terminated', 'base_fitness', 'bio_stable_time',
          'bio_longest', 'max_pelvis_yaw_deg', 'max_pelvis_tilt_deg',
          'mean_com_speed', 'mean_support_distance', 'loaded_time',
          'max_left_knee_deg', 'max_right_knee_deg', 'bio_penalty',
          'max_abdomen_x_deg', 'max_abdomen_y_deg', 'max_abdomen_z_deg',
          'mean_abdomen_speed_deg_s', 'spine_penalty', 'passed')


# Seuils et coefficients experimentaux (penalites integrees en secondes).
YAW_LIMIT = 15.0
PELVIS_TILT_LIMIT = 20.0
COM_SPEED_LIMIT = 0.20
SUPPORT_DISTANCE_LIMIT = 0.10
YAW_WEIGHT = 0.8
PELVIS_TILT_WEIGHT = 0.8
COM_SPEED_WEIGHT = 100.0
SUPPORT_DISTANCE_WEIGHT = 200.0
LOAD_WEIGHT = 20.0
# Ordre x (inclinaison), y (flexion), z (torsion).
SPINE_LIMITS = np.array([10., 15., 10.])
SPINE_WEIGHTS = np.array([.08, .05, .08])
SPINE_SPEED_LIMIT = 60.  # deg/s, par articulation
SPINE_SPEED_WEIGHT = .01



def hull(points):
    """Enveloppe convexe des points de contact XY."""
    p = sorted(set(map(tuple, points)))
    if len(p) < 3:
        return p
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        out = []
        for x in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], x) <= 0:
                out.pop()
            out.append(x)
        return out
    return half(p)[:-1] + half(reversed(p))[:-1]


def support_margin(com, points):
    """Distance signee au contour: positive dedans, negative dehors.
    NaN si les contacts ne definissent pas une surface.
    """
    polygon = hull(points)
    if len(polygon) < 3:
        return float('nan')
    inside = True
    distances = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        a, b = np.array(a), np.array(b)
        edge, delta = b-a, com-a
        inside &= bool(edge[0]*delta[1]-edge[1]*delta[0] >= -1e-10)
        t = np.clip(np.dot(delta, edge)/np.dot(edge, edge), 0, 1)
        distances.append(np.linalg.norm(delta-t*edge))
    return float(min(distances) * (1 if inside else -1))


def support_distance(com, points):
    """Distance XY au domaine convexe des contacts, meme degenere.
    Zero dans le domaine, NaN sans contact charge.
    Ce n'est pas une marge de stabilite dynamique.
    """
    polygon = hull(points)
    if not polygon:
        return float('nan')
    if len(polygon) == 1:
        return float(np.linalg.norm(com - np.asarray(polygon[0])))
    if len(polygon) == 2:
        a, b = map(np.asarray, polygon)
        edge = b - a
        t = np.clip(np.dot(com-a, edge)/np.dot(edge, edge), 0, 1)
        return float(np.linalg.norm(com-a-t*edge))
    return max(0., -support_margin(com, points))


def evaluate(env, brain, genome):
    brain.set_genome(genome)
    observation, _ = env.reset(seed=SEED)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = env.unwrapped.dt
    torso = model.body('torso').id
    floor = model.geom('floor').id
    feet = {model.body('left_foot').id, model.body('right_foot').id}
    foot_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] in feet}
    pelvis = model.body('pelvis').id
    left, right = [model.body(f'{side}_foot').id for side in ('left', 'right')]
    knees = [model.jnt_qposadr[model.joint(f'{side}_knee').id]
             for side in ('left', 'right')]
    spine_ids = [model.joint(f'abdomen_{axis}').id for axis in 'xyz']
    spine_qpos = model.jnt_qposadr[spine_ids]
    spine_dof = model.jnt_dofadr[spine_ids]
    spine_peak = np.zeros(3)
    spine_speed_sum = spine_penalty = 0.
    mass = float(model.body_mass.sum())
    weight = mass * float(np.linalg.norm(model.opt.gravity))
    def center():
        return np.sum(model.body_mass[:, None] * data.xipos, axis=0) / mass
    previous_com = center()
    initial_yaw = np.arctan2(data.xmat[pelvis][3], data.xmat[pelvis][0])
    bio_time = bio_streak = bio_longest = bio_penalty = 0.0
    max_yaw = max_pelvis_tilt = speed_sum = distance_sum = measured_time = loaded_time = 0.0
    knee_peak = np.zeros(2)
    force = np.zeros(6)
    origin = data.qpos[:3].copy()
    stable_time = streak = longest = tilt_sum = 0.0
    height_error = drift = angular_motion = contact_time = energy = 0.0
    terminated = truncated = False
    low, high = env.action_space.low, env.action_space.high

    for tick in range(1, MAX_STEPS + 1):
        action = low + (brain.forward(observation) + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)
        spine_angles = np.abs(np.degrees(data.qpos[spine_qpos]))
        spine_speeds = np.abs(np.degrees(data.qvel[spine_dof]))
        spine_peak = np.maximum(spine_peak, spine_angles)
        spine_speed_sum += dt * float(np.mean(spine_speeds))
        excess = np.maximum(0., spine_angles - SPINE_LIMITS)
        speed_excess = np.maximum(0., spine_speeds - SPINE_SPEED_LIMIT)
        spine_penalty += dt * float(np.dot(SPINE_WEIGHTS, excess**2)
                                    + SPINE_SPEED_WEIGHT * speed_excess.sum())
        upright = float(np.clip(data.xmat[torso][8], -1, 1))
        tilt = float(np.degrees(np.arccos(upright)))
        height = abs(float(data.qpos[2] - origin[2]))
        displacement = float(np.linalg.norm(data.qpos[:2] - origin[:2]))
        contacts = set()
        loads = {left: 0.0, right: 0.0}
        points = []
        for k in range(data.ncon):
            c = data.contact[k]
            if c.geom1 == floor and c.geom2 in foot_geoms:
                body = int(model.geom_bodyid[c.geom2])
            elif c.geom2 == floor and c.geom1 in foot_geoms:
                body = int(model.geom_bodyid[c.geom1])
            else:
                continue
            contacts.add(body)
            mujoco.mj_contactForce(model, data, k, force)
            normal = max(0.0, float(force[0]))
            loads[body] += normal
            if normal > 1e-6:
                points.append(c.pos[:2].copy())
        com = center()
        speed = float(np.linalg.norm((com - previous_com)[:2]) / dt)
        previous_com = com.copy()
        rp = data.xmat[pelvis].reshape(3, 3)
        delta_yaw = np.arctan2(rp[1, 0], rp[0, 0]) - initial_yaw
        yaw = abs(float(np.degrees(np.arctan2(np.sin(delta_yaw), np.cos(delta_yaw)))))
        pelvis_tilt = float(np.degrees(np.arccos(np.clip(rp[2, 2], -1, 1))))
        distance = support_distance(com[:2], points)
        total_load = loads[left] + loads[right]
        # Penalite douce: autorise les transferts temporaires et ne force pas 50/50.
        imbalance = abs(loads[left] - loads[right]) / max(total_load, 1e-9)
        load_cost = max(0., imbalance - .6) + max(0., .2 - total_load / weight)
        # Sans contact charge, appliquer un cout explicite plutot que NaN ou zero.
        distance_cost = max(0., distance - SUPPORT_DISTANCE_LIMIT) if np.isfinite(distance) else .20
        bio_penalty += dt * (YAW_WEIGHT * max(0., yaw - YAW_LIMIT)
                             + PELVIS_TILT_WEIGHT * max(0., pelvis_tilt - PELVIS_TILT_LIMIT)
                             + COM_SPEED_WEIGHT * max(0., speed - COM_SPEED_LIMIT)
                             + SUPPORT_DISTANCE_WEIGHT * distance_cost
                             + LOAD_WEIGHT * load_cost)
        max_yaw = max(max_yaw, yaw)
        max_pelvis_tilt = max(max_pelvis_tilt, pelvis_tilt)
        speed_sum += speed * dt
        if np.isfinite(distance):
            distance_sum += distance * dt
            measured_time += dt
        loaded_time += dt if min(loads.values()) >= .05 * weight else 0.
        knee_peak = np.maximum(knee_peak, -np.degrees(data.qpos[knees]))
        both_feet = len(contacts) == 2
        # Une posture stable autorise une inclinaison et une flexion moderees.
        stable = (not terminated and tilt <= 20 and height <= .20
                  and displacement <= .30 and bool(contacts))
        if stable:
            stable_time += dt
            streak += dt
            longest = max(longest, streak)
        else:
            streak = 0.0
        bio_stable = (stable and yaw <= YAW_LIMIT and pelvis_tilt <= PELVIS_TILT_LIMIT
                      and speed <= COM_SPEED_LIMIT and np.isfinite(distance)
                      and distance <= SUPPORT_DISTANCE_LIMIT and total_load >= .2 * weight)
        if bio_stable:
            bio_time += dt
            bio_streak += dt
            bio_longest = max(bio_longest, bio_streak)
        else:
            bio_streak = 0.
        tilt_sum += tilt * dt
        height_error += height * dt
        drift += displacement * dt
        angular_motion += float(np.linalg.norm(data.qvel[3:6])) * dt
        contact_time += dt if both_feet else 0.0
        energy += float(np.sum(action ** 2)) * dt
        if terminated or truncated:
            break

    duration = tick * dt
    base_passed = (tick == MAX_STEPS and not terminated
              and longest >= .95 * MAX_STEPS * dt and stable)
    # Recompenses: duree, stabilite continue et appuis.
    # Penalites: inclinaison, hauteur, derive, rotation, effort et terminaison.
    passed = base_passed and bio_longest >= .95 * MAX_STEPS * dt and bio_stable
    base_fitness = (100 * duration + 200 * stable_time + 150 * longest
               + 20 * contact_time + 300 * int(base_passed)
               - 2 * tilt_sum - 100 * height_error - 80 * drift
               - 15 * angular_motion - .5 * energy - 300 * int(terminated))
    fitness = base_fitness - bio_penalty - spine_penalty
    return (fitness, duration, stable_time, longest, tilt_sum / duration,
            height_error, drift, angular_motion, contact_time, terminated,
            base_fitness, bio_time, bio_longest, max_yaw, max_pelvis_tilt,
            speed_sum / duration, distance_sum / measured_time if measured_time else float('nan'),
            loaded_time, *knee_peak, bio_penalty, *spine_peak,
            spine_speed_sum / duration, spine_penalty, passed)


def init_worker():
    global worker_env, worker_brain
    worker_env = gym.make('Humanoid-v5')
    worker_brain = NeuralNetwork(worker_env.observation_space.shape[0],
                                 worker_env.action_space.shape[0])


def evaluate_worker(genome):
    return evaluate(worker_env, worker_brain, genome)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--experience', default='foundation_001c')
    parser.add_argument('--seed-genome', default='foundation_001b/generation_100.npy')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.generations, args.workers) < 1:
        parser.error('generations et workers doivent etre positifs')
    directory = BASE_DIR / args.experience
    if directory.resolve() in {(BASE_DIR / name).resolve() for name in ('foundation_001', 'foundation_001b')}:
        parser.error('Les experiences precedentes doivent rester intactes')
    checkpoint = directory / 'checkpoint.npz'
    history = directory / 'history.csv'
    if args.resume and not checkpoint.is_file():
        parser.error('checkpoint introuvable')
    if not args.resume and directory.exists():
        parser.error('experience existante: utiliser --resume ou un autre nom')
    np.random.seed(SEED)
    env = gym.make('Humanoid-v5')
    brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
    ga = GeneticAlgorithm(population_size=POPULATION_SIZE, mutation_rate=.05,
                          mutation_strength=.03, elite_count=5)
    pool = None
    try:
        if args.resume:
            with np.load(checkpoint) as state:
                population = [g.copy() for g in state['population']]
                start = int(state['generation']) + 1
                np.random.set_state(('MT19937', state['rng_keys'], int(state['rng_pos']),
                                     int(state['rng_gauss']), float(state['rng_cached'])))
        else:
            path = BASE_DIR / args.seed_genome
            if not path.is_file():
                parser.error(f'genome introuvable: {path}')
            champion = np.load(path)
            brain.set_genome(champion)  # Verifie la compatibilite du genome.
            population = [champion.copy()]
            population += [ga.mutate(champion) for _ in range(139)]
            population += [ga.create_random_genome(champion.size) for _ in range(60)]
            directory.mkdir(parents=True)
            with history.open('w', newline='') as f:
                csv.writer(f).writerow(('generation', 'average_score', *FIELDS))
            start = 1
        if args.workers > 1:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=init_worker)
        start_time = time.monotonic()
        print(f'Foundation 001C | Population {POPULATION_SIZE} | Workers {args.workers}')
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
            population = ga.next_generation(population, scores)
            with history.open('a', newline='') as f:
                csv.writer(f).writerow((generation, float(scores.mean()), *r))
            rng = np.random.get_state()
            tmp = directory / 'checkpoint.tmp.npz'
            np.savez(tmp, population=np.array(population), generation=generation,
                     rng_keys=rng[1], rng_pos=rng[2], rng_gauss=rng[3], rng_cached=rng[4])
            tmp.replace(checkpoint)
            print(f'Gen {generation:04d} | Fitness {r[0]:.2f} | Survie {r[1]:.2f}s '
                  f'| Stable {r[2]:.2f}s | Stable continu {r[3]:.2f}s '
                  f'| Torse {r[4]:.1f} deg | Deux appuis {r[8]:.2f}s '
                  f'| Bio continu {r[12]:.2f}s | Yaw max {r[13]:.1f} deg '
                  f'| COM vit {r[15]:.3f}m/s | COM dist {r[16]:.3f}m '
                  f'| Dos max X/Y/Z {r[21]:.1f}/{r[22]:.1f}/{r[23]:.1f} deg '
                  f'| Cout dos {r[25]:.2f} '
                  f'| Valides {len(eligible)} | Temps {time.monotonic()-start_time:.1f}s', flush=True)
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
