"""DARWIN 018 : transfert du poids, premier pas et reprise de charge."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
import gymnasium as gym
import mujoco
from neural_network import NeuralNetwork
from evolution_007 import GeneticAlgorithm

POPULATION_SIZE = 200
MAX_STEPS = 500
SEED = 42
BASE_DIR = Path(__file__).parent / 'experiences'
NAMES = ('Mobilite', 'Equilibre', 'Transfert du poids', 'Premier pas', 'Marche')
FEET = ('left', 'right')
FIELDS = ('fitness', 'distance', 'duration', 'stable_time', 'flex_time',
          'left_range', 'right_range', 'left_support', 'right_support',
          'step_streak', 'sliding', 'lateral_path', 'loaded_left', 'loaded_right',
          'support_switches', 'raw_steps', 'com_error', 'swing_lift',
          'swing_advance', 'landing_load_time', 'passed')


def evaluate(env, brain, genome, phase):
    brain.set_genome(genome)
    obs, _ = env.reset(seed=SEED)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = env.unwrapped.dt
    torso = model.body('torso').id
    floor = model.geom('floor').id
    bodies = [model.body(f + '_foot').id for f in FEET]
    geoms = [model.geom(f + '_foot').id for f in FEET]
    knees = [int(model.joint(f + '_knee').qposadr[0]) for f in FEET]
    def contacts():
        pairs = {(int(c.geom1), int(c.geom2)) for c in data.contact}
        return np.array([(g, floor) in pairs or (floor, g) in pairs for g in geoms])
    # Normal contact forces on the horizontal floor, in newtons.
    weight = float(np.sum(model.body_mass) * np.linalg.norm(model.opt.gravity))
    force = np.zeros(6, dtype=np.float64)
    foot_index = {g: i for i, g in enumerate(geoms)}
    def foot_loads():
        loads = np.zeros(2)
        for k in range(data.ncon):
            c = data.contact[k]
            a, b = int(c.geom1), int(c.geom2)
            other = b if a == floor else a if b == floor else -1
            if other in foot_index:
                mujoco.mj_contactForce(model, data, k, force)
                loads[foot_index[other]] += max(0.0, force[0])
        return loads
    pos = data.xpos[bodies].copy()
    contact = contacts()
    origin = data.qpos[:3].copy()
    previous = origin[:2].copy()
    knee_min = np.full(2, np.inf)
    knee_max = np.full(2, -np.inf)
    support = np.zeros(2)
    support_peak = np.zeros(2)
    takeoff = [None, None]
    air = np.zeros(2)
    clearance = np.zeros(2)
    supported_air = np.zeros(2)
    stable_time = flex_time = mobility = upright_time = 0.0
    sliding = lateral = energy = yaw_cost = 0.0
    step_quality = 0.0
    best_swing_lift = best_swing_advance = best_landing_load = 0.0
    streak = best_streak = 0
    last = None
    loaded = np.zeros(2)
    loaded_peak = np.zeros(2)
    last_support = None
    switches = raw_steps = 0
    com_error = transfer_quality = 0.0
    pending = None
    pending_time = pending_hold = 0.0
    recovery = recovery_peak = 0.0
    low, high = env.action_space.low, env.action_space.high
    terminated = False
    for tick in range(1, MAX_STEPS + 1):
        action = low + (brain.forward(obs) + 1) * (high - low) / 2
        obs, _, terminated, truncated, _ = env.step(action)
        rotation = data.xmat[torso].reshape(3, 3)
        upright = float(rotation[2, 2])
        yaw = abs(np.arctan2(rotation[1, 0], rotation[0, 0]))
        new_pos = data.xpos[bodies].copy()
        new_contact = contacts()
        xy = data.qpos[:2].copy()
        lateral += abs(xy[1] - previous[1])
        previous = xy
        energy += float(np.sum(action ** 2))
        yaw_cost += yaw * dt
        upright_time += max(0, upright) * dt
        angles = np.maximum(0, -np.degrees(data.qpos[knees]))
        stable = (not terminated and upright > .90 and yaw < .65
                  and data.qpos[2] > origin[2] - .30 and np.any(new_contact))
        if stable:
            stable_time += dt
            knee_min = np.minimum(knee_min, angles)
            knee_max = np.maximum(knee_max, angles)
            # Smooth reward for moderate flexion of both knees, not deep squats.
            flex = np.clip((angles - 5) / 25, 0, 1) * np.clip((85 - angles) / 30, 0, 1)
            mobility += float(np.mean(flex)) * dt
            if np.all((angles >= 20) & (angles <= 65)):
                flex_time += dt
        # A contact alone does not mean the foot carries the body.
        loads = foot_loads()
        total_load = float(loads.sum())
        com = data.subtree_com[torso]
        for i in range(2):
            j = 1 - i
            share = loads[i] / max(total_load, 1e-9)
            lateral_error = abs(float(com[1] - new_pos[i, 1]))
            if stable and new_contact[i]:
                # Dense feedback; tolerate dynamic fore/aft COM motion.
                transfer_quality += dt * share * np.clip(1 - lateral_error / .30, 0, 1)
                if not new_contact[j]:
                    com_error += dt * max(0, lateral_error - .12)
            carrying = (stable and new_contact[i] and share >= .70
                        and loads[i] >= .55 * weight and lateral_error <= .25)
            loaded[i] = loaded[i] + dt if carrying else 0.0
            loaded_peak[i] = max(loaded_peak[i], loaded[i])
            if loaded[i] >= .09 and last_support != i:
                if last_support is not None:
                    switches += 1
                last_support = i
        for i in range(2):
            j = 1 - i
            if contact[i] and new_contact[i]:
                sliding += np.linalg.norm(new_pos[i, :2] - pos[i, :2])
            # Continuous single support with the opposite foot raised.
            if stable and new_contact[i] and not new_contact[j] and new_pos[j, 2] - new_pos[i, 2] >= .025:
                support[i] += dt
                support_peak[i] = max(support_peak[i], support[i])
            else:
                support[i] = 0
            if contact[i] and not new_contact[i]:
                takeoff[i] = pos[i].copy()
                air[i] = clearance[i] = supported_air[i] = 0
            if not new_contact[i] and takeoff[i] is not None:
                air[i] += dt
                clearance[i] = max(clearance[i], new_pos[i, 2] - takeoff[i][2])
                if stable and new_contact[j]:
                    supported_air[i] += dt
                    # Dense feedback before a complete step is discovered.
                    forward = max(0.0, float(new_pos[i, 0] - takeoff[i][0]))
                    lift = min(1.0, clearance[i] / .05)
                    step_quality += dt * lift * min(1.0, forward / .12)
                    if loaded[j] > 0:
                        best_swing_lift = max(best_swing_lift, clearance[i])
                        # Discount forward motion when the foot barely clears the floor.
                        best_swing_advance = max(best_swing_advance, forward * lift)
            if new_contact[i] and not contact[i]:
                valid = (takeoff[i] is not None and stable and new_contact[j]
                         and .06 <= air[i] <= .8 and clearance[i] >= .025
                         and supported_air[i] >= .06
                         and new_pos[i, 0] - takeoff[i][0] >= .08)
                if valid:
                    raw_steps += 1
                    # A landing is only a candidate: it must accept weight next.
                    if pending is not None:
                        streak, last = 0, None
                    pending = i
                    pending_time = pending_hold = 0.0
                else:
                    streak, last = 0, None
                    pending = None
                takeoff[i] = None
        if pending is not None:
            pending_time += dt
            i = pending
            if not stable or not new_contact[i] or pending_time > .60:
                pending = None
                streak, last = 0, None
            else:
                # Require sustained load AFTER landing, not just an impact.
                pending_hold = pending_hold + dt if loaded[i] > 0 else 0.0
                best_landing_load = max(best_landing_load, pending_hold)
                if pending_hold >= .09:
                    streak = streak + 1 if last != i else 1
                    last = i
                    best_streak = max(best_streak, streak)
                    pending = None
                    recovery = 0.0
        if not stable:
            streak, last = 0, None
            pending = None
            last_support = None
        recovery = recovery + dt if stable and streak >= 5 else 0.0
        recovery_peak = max(recovery_peak, recovery)
        pos, contact = new_pos, new_contact
        if terminated or truncated:
            break
    duration = tick * dt
    distance = float(data.qpos[0] - origin[0])
    ranges = np.where(np.isfinite(knee_min), knee_max - knee_min, 0)
    ranges = np.clip(ranges, 0, 180)
    balance = 180 * np.sum(np.minimum(support_peak, .6)) + 180 * min(support_peak)
    common = (100 * stable_time + 40 * upright_time - 100 * sliding
              - 180 * lateral - 40 * yaw_cost - .05 * energy - 80 * terminated)
    mobility_score = 180 * mobility + 100 * flex_time + 2 * np.sum(np.minimum(ranges, 35))
    if phase == 1:
        score = common + mobility_score - 60 * abs(distance)
        passed = stable_time >= 2 and flex_time >= .4 and min(ranges) >= 15
    elif phase == 2:
        score = common + .35 * mobility_score + balance - 30 * abs(distance)
        passed = stable_time >= 2 and min(support_peak) >= .3
    elif phase == 3:
        # Learn alternating loaded supports before prioritizing distance.
        transfer = 160 * np.sum(np.minimum(loaded_peak, .6)) + 180 * min(loaded_peak)
        first_step = (70 * min(best_swing_lift / .05, 1.0)
                      + 100 * min(best_swing_advance / .08, 1.0)
                      + 60 * (raw_steps > 0)
                      + 120 * min(best_landing_load / .09, 1.0))
        score = (common + .35 * mobility_score + .6 * balance + transfer
                 + 100 * transfer_quality + 60 * min(switches, 6) + first_step
                 - 150 * com_error - 30 * max(0.0, -distance))
        passed = stable_time >= 2 and min(loaded_peak) >= .15 and switches >= 2
    else:
        # Preserve earlier skills softly; do not force both knees to bend together.
        symmetry = 2 * abs(min(ranges[0], 35) - min(ranges[1], 35))
        score = (common + .25 * mobility_score + .6 * balance
                 + 100 * transfer_quality + 150 * step_quality
                 + 350 * best_streak + 150 * distance
                 - 150 * com_error - symmetry - 150 * terminated)
        if phase == 4:
            passed = best_streak >= 2 and distance >= .15
        else:
            # Five confirmed steps, then at least .3 s stable; survive the episode.
            passed = (best_streak >= 5 and distance >= .4 and recovery_peak >= .3 and stable
                      and not terminated and tick == MAX_STEPS)
    return (float(score), distance, duration, stable_time, flex_time,
            float(ranges[0]), float(ranges[1]), float(support_peak[0]),
            float(support_peak[1]), best_streak, float(sliding), lateral, float(loaded_peak[0]),
            float(loaded_peak[1]), switches, raw_steps, float(com_error), float(best_swing_lift),
            float(best_swing_advance), float(best_landing_load), bool(passed))


worker_env = worker_brain = None

def init_worker():
    global worker_env, worker_brain
    worker_env = gym.make('Humanoid-v5')
    worker_brain = NeuralNetwork(worker_env.observation_space.shape[0], worker_env.action_space.shape[0])


def evaluate_worker(task):
    genome, phase = task
    return evaluate(worker_env, worker_brain, genome, phase)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as state:
        population = state['population'].copy()
        phase = int(state['phase'])
        generation = int(state['generation'])
        rng = ('MT19937', state['rng_keys'], int(state['rng_pos']),
               int(state['rng_gauss']), float(state['rng_cached']))
    return population, phase, generation, rng


def write_checkpoint(path, population, phase, generation):
    rng = np.random.get_state()
    temporary = path.with_suffix('.tmp.npz')
    np.savez(temporary, population=np.asarray(population), phase=phase,
             generation=generation, rng_keys=rng[1], rng_pos=rng[2],
             rng_gauss=rng[3], rng_cached=rng[4])
    temporary.replace(path)


def trim_history(history, generation):
    # A stopped run can have written a CSV row before committing its checkpoint.
    with history.open(newline='') as file:
        rows = csv.reader(file)
        header = next(rows)
        recorded = list(rows)
    committed = [row for row in recorded if row and int(row[0]) <= generation]
    if len(committed) != len(recorded):
        temporary = history.with_suffix('.tmp')
        with temporary.open('w', newline='') as file:
            csv.writer(file).writerows([header, *committed])
        temporary.replace(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generations', type=int, default=200,
                        help='nombre de générations supplémentaires à exécuter')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--experience', default='experience_018')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true',
                      help='reprendre le checkpoint de la destination')
    mode.add_argument('--from-experience',
                      help='expérience source pour un nouveau run (défaut : experience_017)')
    mode.add_argument('--evaluate-genome', type=Path,
                      help='mesurer un fichier .npy en phases 3 et 4, sans entraîner')
    args = parser.parse_args()
    if args.workers < 1 or args.generations < 1:
        parser.error('workers et generations doivent être positifs')
    directory = BASE_DIR / args.experience
    checkpoint = directory / 'checkpoint.npz'
    history = directory / 'history.csv'
    env = gym.make('Humanoid-v5')
    brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
    if args.evaluate_genome is not None:
        if not args.evaluate_genome.is_file():
            parser.error(f'génome introuvable : {args.evaluate_genome}')
        try:
            genome = np.load(args.evaluate_genome, allow_pickle=False)
            if genome.shape != brain.get_genome().shape:
                parser.error('génome incompatible avec le réseau')
            for phase in (3, 4):
                metrics = evaluate(env, brain, genome, phase)
                print(f'Phase {phase} : {NAMES[phase - 1]}')
                for name, value in zip(FIELDS, metrics):
                    print(f'  {name}: {value}')
        finally:
            env.close()
        return

    source = args.from_experience or 'experience_017'
    source_checkpoint = checkpoint if args.resume else BASE_DIR / source / 'checkpoint.npz'
    if not source_checkpoint.is_file():
        parser.error(f'checkpoint introuvable : {source_checkpoint}')
    if not args.resume and directory.exists():
        parser.error('expérience de destination existante : utiliser --resume ou un autre nom')
    population, phase, last_generation, rng = load_checkpoint(source_checkpoint)
    if population.shape != (POPULATION_SIZE, *brain.get_genome().shape):
        parser.error('population du checkpoint incompatible avec ce réseau ou ce training')
    if phase not in range(1, len(NAMES) + 1) or last_generation < 0:
        parser.error('phase ou génération invalide dans le checkpoint')
    np.random.set_state(rng)
    ga = GeneticAlgorithm(population_size=POPULATION_SIZE, mutation_rate=.10, mutation_strength=.05)
    if args.resume:
        trim_history(history, last_generation)
    else:
        directory.mkdir(parents=True)
        with history.open('w', newline='') as file:
            csv.writer(file).writerow(('generation', 'phase', 'average_score', *FIELDS, 'next_phase'))
        write_checkpoint(checkpoint, population, phase, last_generation)
    start = last_generation + 1
    end = last_generation + args.generations
    print(f'DARWIN 018 | Générations {start}–{end} | Phase {phase}: {NAMES[phase - 1]}', flush=True)
    pool = None
    start_time = time.monotonic()
    try:
        if args.workers > 1:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=init_worker)
        for generation in range(start, end + 1):
            results = (pool.map(evaluate_worker, [(g, phase) for g in population], chunksize=1)
                       if pool else [evaluate(env, brain, g, phase) for g in population])
            scores = np.array([r[0] for r in results])
            if not np.all(np.isfinite(scores)):
                raise RuntimeError('fitness non finie')
            best = int(np.argmax(scores))
            eligible = [i for i, r in enumerate(results) if r[-1]]
            winner = max(eligible, key=lambda i: scores[i]) if eligible else None
            next_phase = min(5, phase + 1) if eligible else phase
            np.save(directory / f'generation_{generation:03d}.npy', population[best])
            if winner is not None:
                np.save(directory / f'phase_{phase}_validated.npy', population[winner])
            next_population = ga.next_generation(population, scores)
            if winner is not None:
                next_population[-1] = population[winner].copy()
            r = results[best]
            with history.open('a', newline='') as f:
                csv.writer(f).writerow((generation, phase, float(scores.mean()), *r, next_phase))
            write_checkpoint(checkpoint, next_population, next_phase, generation)
            print(f'Gen {generation:04d} | Phase {phase}: {NAMES[phase-1]} | Fitness {r[0]:.2f} | Stable {r[3]:.2f}s | Flexion {r[4]:.2f}s | Amplitude G/D {r[5]:.1f}/{r[6]:.1f} deg | Appui G/D {r[7]:.2f}/{r[8]:.2f}s | Appui charge G/D {r[12]:.2f}/{r[13]:.2f}s | Transferts {r[14]} | Pas poses {r[15]} | Pas confirmes {r[9]} | Distance {r[1]:.2f}m | Lever {r[17]:.3f}m | Avance ponderee {r[18]:.3f}m | Charge apres pose {r[19]:.3f}s | Temps {time.monotonic()-start_time:.1f}s', flush=True)
            if next_phase != phase:
                print(f'PHASE {phase} VALIDEE -> PHASE {next_phase}', flush=True)
            if phase == 5 and winner is not None:
                print('OBJECTIF DE MARCHE ATTEINT selon les mesures; verifier en replay.', flush=True)
                break
            phase, population = next_phase, next_population
    except KeyboardInterrupt:
        print('Interruption: dernier checkpoint termine conserve.')
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        env.close()

if __name__ == '__main__':
    main()
