"""DARWIN Foundation 002G: Active Balance: selection par stabilite, survie et qualite continue."""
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
from evolution_001E import GeneticAlgorithm, diversity

# Selection multi-objectifs: les quotas incluent les elites.
GROUPS = (('balance', 70), ('survival', 40), ('soft_balance', 70))
DEFAULT_SEEDS = ['foundation_002F/generation_500.npy',
                 'foundation_002F/survival/generation_500.npy',
                 'foundation_002F/survival/generation_11.npy',
                 'foundation_002F/posture/generation_500.npy',
                 'foundation_001D/generation_236.npy']


def balance_quality(tilt, pelvis_tilt, height, outside, capture_out, speed,
                    load_ratio, supported, terminated):
    """Score continu 0..1; aucun changement des criteres de validation."""
    if terminated or not supported:
        return 0.0
    # Echelles experimentales: posture, position et vitesse du COM.
    # Une petite amelioration reste visible meme hors des seuils stricts.
    error = ((tilt/20.)**2 + (pelvis_tilt/20.)**2 + (height/.20)**2
             + (outside/.05)**2 + (capture_out/.08)**2 + (speed/.25)**2) / 6.
    return float(np.exp(-error) * min(1., max(0., load_ratio)))


def objective(r, group):
    # Les objectifs de selection sont independants du score global.
    if group == 'balance':
        return (r[-1], r[3], r[2], r[1], r[0])
    if group == 'survival':
        return (r[-1], r[1], r[3], r[2], r[0])
    if group == 'soft_balance':
        return (r[-1], r[43], r[3], r[1], r[0])
    if group == 'posture':
        # Evite de favoriser une posture immobile qui tombe immediatement.
        quality = -(r[4] + r[16] + 30*r[18] + 5*r[42]/max(r[1], .015))
        return (r[-1], min(r[3], 2.), min(r[1], 4.), quality, r[3], r[0])
    if group == 'bilateral':
        return (min(.30, r[38], r[39]), min(r[36], r[37]), min(r[34], r[35]), r[0])
    if group == 'recovery':
        return (r[25] > 0, r[24] >= 3, r[29] + .25*r[30], r[29], r[28], r[24], r[27], r[0])
    raise ValueError(group)

def specialized_generation(ga, population, results, stagnation=0):
    children, origins = [], []
    for group, quota in GROUPS:
        ranked = sorted(range(len(population)), key=lambda i: objective(results[i], group), reverse=True)
        parents, seen = [], set()
        for i in ranked:
            g = population[i]
            if g.tobytes() not in seen:
                parents.append(g)
                seen.add(g.tobytes())
            if len(parents) == 15:
                break
        elite = min(2, len(parents))
        children.extend(g.copy() for g in parents[:elite])
        origins.extend([group + ':elite'] * elite)
        # Exploration accrue apres 25 generations sans record de stabilite.
        schedule = (0,0,0,0,1,1,1,2,2,3) if stagnation < 25 else (0,0,1,1,1,2,2,2,3,3)
        for j in range(quota - elite):
            name, rate, strength = ga.MUTATIONS[schedule[j % 10]]
            # Une moitie des descendants explore les trois meilleurs parents.
            n = min(3, len(parents)) if j % 2 == 0 else len(parents)
            parent = parents[np.random.randint(n)]
            children.append(ga.mutate(parent, rate, strength))
            origins.append(group + ':' + name)
    children.extend(ga.create_random_genome(population[0].size) for _ in range(20))
    origins.extend(['random'] * 20)
    return children, origins


POPULATION_SIZE = 200
MAX_STEPS = 667
SEED = 42
BASE_DIR = Path(__file__).parent / 'experiences'
FIELDS = ('fitness', 'duration', 'stable_time', 'longest_stable',
          'mean_tilt_deg', 'height_error', 'drift', 'angular_motion',
          'foot_contact_time', 'terminated', 'spine_angle_cost',
          'spine_speed_cost', 'base_fitness_002F', 'spine_adjusted_fitness_002F',
          'com_outside_cost', 'pelvis_cost', 'mean_pelvis_tilt_deg',
          'support_time', 'mean_com_speed', 'risk_time', 'recovery_count',
          'first_recovery_s', 'capture_cost', 'final_stable', 'step_stage', 'corrective_steps', 'step_bonus', 'swing_progress', 'landing_progress', 'recovery_progress', 'post_quality', 'post_loaded_s', 'post_speed_score', 'post_pelvis_score', 'left_steps', 'right_steps', 'left_swing_progress', 'right_swing_progress', 'left_support_streak', 'right_support_streak', 'left_loaded_s', 'right_loaded_s', 'yaw_cost', 'soft_balance_s', 'passed')


# Ordre: flexion, inclinaison laterale, torsion.
SPINE_JOINTS = ('abdomen_y', 'abdomen_x', 'abdomen_z')
ANGLE_LIMITS = np.array([15., 10., 10.])  # degres autour de qpos0
SPEED_LIMIT = 2.0  # rad/s
ANGLE_WEIGHT = 15.0
SPEED_WEIGHT = 2.0


# Hypotheses de depart, a calibrer avec les diagnostics.
COM_TOLERANCE = .025  # m, marge autour des contacts
COM_WEIGHT = 20.0
PELVIS_LIMIT = 12.0  # degres par rapport a la verticale
PELVIS_WEIGHT = 10.0


def cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])


def convex_hull(points):
    """Enveloppe convexe CCW; conserve les cas point et segment."""
    pts = sorted(set(tuple(map(float, p)) for p in points))
    if len(pts) <= 1:
        return pts
    lower, upper = [], []
    for seq, part in ((pts, lower), (reversed(pts), upper)):
        for p in seq:
            while len(part) >= 2 and cross(part[-2], part[-1], p) <= 0:
                part.pop()
            part.append(p)
    return lower[:-1] + upper[:-1]


def outside_distance(point, points):
    """Distance XY au polygone, zero dedans, NaN sans appui."""
    hull = convex_hull(points)
    if not hull:
        return float('nan')
    p = np.asarray(point)
    if len(hull) == 1:
        return float(np.linalg.norm(p - hull[0]))
    edges = list(zip(hull, hull[1:] + hull[:1]))
    if len(hull) >= 3 and all(cross(a, b, p) >= -1e-12 for a, b in edges):
        return 0.0
    distances = []
    for a, b in edges:
        a, b = np.asarray(a), np.asarray(b)
        d = b - a
        t = np.clip(np.dot(p-a, d)/np.dot(d, d), 0., 1.)
        distances.append(np.linalg.norm(p-a-t*d))
    return float(min(distances))


class RecoveryTracker:
    """Un episode exige un risque persistant, puis un retour stable persistant."""
    def __init__(self):
        self.risk_streak = self.safe_streak = self.risk_time = 0.0
        self.active = False
        self.count = 0
        self.first_recovery = -1.0

    def update(self, risk, safe, dt, time_s):
        self.risk_time += dt if risk else 0.0
        self.risk_streak = self.risk_streak + dt if risk else 0.0
        if not self.active and self.risk_streak >= .09 - 1e-9:
            self.active = True
            self.safe_streak = 0.0
        if self.active:
            self.safe_streak = self.safe_streak + dt if safe else 0.0
            if self.safe_streak >= .45 - 1e-9:
                self.count += 1
                if self.first_recovery < 0:
                    self.first_recovery = time_s
                self.active = False
                self.safe_streak = self.risk_streak = 0.0


class StepTracker:
    """Detecte un pas correctif, sans imposer le pied ni la direction.

    Les positions sont celles des corps des pieds (pas de la semelle).
    Les seuils sont des hypotheses experimentales.
    """
    def __init__(self):
        self.previous = None
        self.armed = False
        self.safe_time = 0.0
        self.recent_risk = -100.0
        self.swings = [None, None]
        self.pending = None
        self.stage = 0
        self.count = 0
        self.swing_progress = self.landing_progress = self.recovery_progress = 0.0
        self.post = None
        self.side_count = [0, 0]
        self.side_swing = [0., 0.]
        self.post_quality = self.post_loaded_s = 0.0
        self.post_speed_score = self.post_pelvis_score = 0.0

    def update_post(self, loads, weight, speed, tilt, yaw_rate, supported, dt, now):
        """Shaping borne sur les 450 ms suivant un vrai contact de stade 3.
        Une chute precoce ne peut pas obtenir une moyenne parfaite.
        Les seuils sont experimentaux; la validation 002C reste inchangee.
        """
        if self.post is None:
            return
        p = self.post
        elapsed = now - p['landing']
        if elapsed > .45 + 1e-9:
            self.post = None
            return
        interval = min(dt, max(0., .45 - p['elapsed']))
        p['elapsed'] += interval
        load = float(np.clip(loads[p['foot']] / (.35 * weight), 0., 1.))
        slow = float(np.clip(1. - speed/.50, 0., 1.))
        upright = float(np.clip(1. - max(0., tilt-12.)/25., 0., 1.))
        yaw = float(np.clip(1. - abs(yaw_rate)/180., 0., 1.))
        pelvis = .5 * (upright + yaw)
        if supported:
            p['loaded'] += interval * int(loads[p['foot']] >= .10*weight)
            p['speed'] += interval * slow
            p['pelvis'] += interval * pelvis
            p['quality'] += interval * (.40*load + .30*slow + .30*pelvis)
        quality = p['quality']/.45
        # Toutes les mesures annexes viennent du meme episode que la qualite.
        if quality > self.post_quality:
            self.post_quality = quality
            self.post_loaded_s = p['loaded']
            self.post_speed_score = p['speed']/.45
            self.post_pelvis_score = p['pelvis']/.45

    def update(self, positions, contact, loads, weight, capture, risk, stable,
               dt, now, terminated, speed=0., pelvis_tilt=0., yaw_rate=0., supported=True):
        self.safe_time = self.safe_time + dt if stable else 0.0
        if self.safe_time >= .30 - 1e-9:
            self.armed = True
        if self.armed and risk:
            self.recent_risk = now
        if terminated:
            self.pending = None
            self.post = None
            self.swings = [None, None]
            return
        self.update_post(loads, weight, speed, pelvis_tilt, yaw_rate, supported, dt, now)
        if self.pending is not None:
            landing, safe, foot = self.pending
            safe = safe + dt if stable else 0.0
            if now - landing <= 1.2:
                self.recovery_progress = max(self.recovery_progress, min(1., safe/.45))
            if now - landing > 1.2:
                self.pending = None
            elif safe >= .45 - 1e-9:
                self.stage = 4
                self.count += 1
                self.side_count[foot] += 1
                self.pending = None
                self.recent_risk = -100.0
            else:
                self.pending = (landing, safe, foot)
        if self.previous is not None:
            old_pos, old_contact = self.previous
            for i in range(2):
                other = 1-i
                if (old_contact[i] and not contact[i] and now-self.recent_risk <= .30
                        and loads[other] >= .35*weight and self.pending is None):
                    self.swings[i] = dict(start=old_pos[i].copy(), target=capture.copy(),
                                          time=now-dt, lift=0., stage=0)
                swing = self.swings[i]
                if swing is None:
                    continue
                air = now-swing['time']
                if air > .8 or loads[other] < .20*weight and not contact[i]:
                    self.swings[i] = None
                    continue
                start, target = swing['start'], swing['target']
                swing['lift'] = max(swing['lift'], positions[i,2]-start[2])
                displacement = np.linalg.norm(positions[i,:2]-start[:2])
                improvement = (np.linalg.norm(target-start[:2])
                               - np.linalg.norm(target-positions[i,:2]))
                # Progres borne, mesure seulement pendant un swing arme.
                lift_fraction = np.clip(swing['lift']/.02, 0., 1.)
                motion_fraction = min(np.clip(displacement/.06, 0., 1.), np.clip(improvement/.03, 0., 1.))
                air_fraction = np.clip(air/.06, 0., 1.)
                progress = float(air_fraction * lift_fraction * (.25 + .75*motion_fraction))
                self.swing_progress = max(self.swing_progress, progress)
                self.side_swing[i] = max(self.side_swing[i], progress)
                if contact[i]:
                    self.landing_progress = max(self.landing_progress, progress * float(np.clip(loads[i]/(.10*weight), 0., 1.)))
                if air >= .06-1e-9 and swing['lift'] >= .02:
                    swing['stage'] = max(swing['stage'], 1)
                    if displacement >= .06 and improvement >= .03:
                        swing['stage'] = 2
                    self.stage = max(self.stage, swing['stage'])
                if contact[i]:
                    if (self.pending is None and swing['stage'] == 2 and displacement >= .06 and improvement >= .03
                            and loads[i] >= .10*weight):
                        self.stage = max(self.stage, 3)
                        self.pending = (now, 0., i)
                        self.post = dict(landing=now, foot=i, elapsed=0., loaded=0.,
                                         speed=0., pelvis=0., quality=0.)
                    self.swings[i] = None
        self.previous = (positions.copy(), tuple(contact))

    @property
    def bonus(self):
        return (0, 25, 75, 150, 400)[self.stage]


class SupportTracker:
    """Appui dominant stable: au moins 65% de la charge et 35% du poids.
    Ne confond pas un simple contact avec un appui porteur.
    """
    def __init__(self):
        self.streak = [0., 0.]
        self.longest = [0., 0.]
        self.loaded = [0., 0.]

    def update(self, loads, weight, stable, dt):
        total = sum(loads)
        for i, load in enumerate(loads):
            if stable and load >= .10 * weight:
                self.loaded[i] += dt
            dominant = stable and total > 0 and load >= .35*weight and load/total >= .65
            self.streak[i] = self.streak[i] + dt if dominant else 0.
            self.longest[i] = max(self.longest[i], self.streak[i])


def evaluate(env, brain, genome, trace=None):
    brain.set_genome(genome)
    observation, _ = env.reset(seed=SEED)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = env.unwrapped.dt
    torso = model.body('torso').id
    floor = model.geom('floor').id
    feet = {model.body('left_foot').id, model.body('right_foot').id}
    foot_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] in feet}
    origin = data.qpos[:3].copy()
    joints = [model.joint(name).id for name in SPINE_JOINTS]
    qadr = model.jnt_qposadr[joints]
    vadr = model.jnt_dofadr[joints]
    neutral = model.qpos0[qadr].copy()
    spine_angle_cost = spine_speed_cost = 0.0
    pelvis = model.body('pelvis').id
    left = model.body('left_foot').id
    right = model.body('right_foot').id
    previous_com = data.subtree_com[0].copy()
    previous_yaw = float(np.degrees(np.arctan2(data.xmat[pelvis][3], data.xmat[pelvis][0])))
    recovery = RecoveryTracker()
    step = StepTracker()
    support = SupportTracker()
    yaw_cost = 0.
    soft_balance_s = 0.
    leg_names = ("left_hip_x", "left_hip_y", "left_hip_z", "left_knee", "right_hip_x", "right_hip_y", "right_hip_z", "right_knee")
    if trace is not None:
        leg_ids = [model.joint(name).id for name in leg_names]
        leg_qadr = model.jnt_qposadr[leg_ids]
        leg_vadr = model.jnt_dofadr[leg_ids]
    weight = float(model.body_mass.sum()) * abs(float(model.opt.gravity[2]))
    capture_cost = 0.0
    force = np.zeros(6)
    com_outside_cost = pelvis_cost = pelvis_tilt_sum = support_time = com_speed_sum = 0.0
    stable_time = streak = longest = tilt_sum = 0.0
    height_error = drift = angular_motion = contact_time = energy = 0.0
    terminated = truncated = False
    low, high = env.action_space.low, env.action_space.high

    for tick in range(1, MAX_STEPS + 1):
        action = low + (brain.forward(observation) + 1) * (high - low) / 2
        observation, _, terminated, truncated, _ = env.step(action)
        upright = float(np.clip(data.xmat[torso][8], -1, 1))
        tilt = float(np.degrees(np.arccos(upright)))
        height = abs(float(data.qpos[2] - origin[2]))
        displacement = float(np.linalg.norm(data.qpos[:2] - origin[:2]))
        contacts = set()
        for k in range(data.ncon):
            c = data.contact[k]
            if c.geom1 == floor and c.geom2 in foot_geoms:
                contacts.add(int(model.geom_bodyid[c.geom2]))
            elif c.geom2 == floor and c.geom1 in foot_geoms:
                contacts.add(int(model.geom_bodyid[c.geom1]))
        both_feet = len(contacts) == 2
        tilt_sum += tilt * dt
        height_error += height * dt
        drift += displacement * dt
        angular_motion += float(np.linalg.norm(data.qvel[3:6])) * dt
        contact_time += dt if both_feet else 0.0
        energy += float(np.sum(action ** 2)) * dt
        # Penalites progressives, integrees dans le temps.
        angles = np.degrees(data.qpos[qadr] - neutral)
        speeds = data.qvel[vadr]
        spine_angle_cost += float(np.sum((np.maximum(np.abs(angles) - ANGLE_LIMITS, 0) / 10)**2)) * dt
        spine_speed_cost += float(np.sum(np.maximum(np.abs(speeds) - SPEED_LIMIT, 0)**2)) * dt
        # Contacts porteurs reels: pas les centres des pieds.
        loads = {left: 0.0, right: 0.0}
        points = []
        for k in range(data.ncon):
            c = data.contact[k]
            geom = c.geom2 if c.geom1 == floor else c.geom1 if c.geom2 == floor else -1
            if geom in foot_geoms:
                mujoco.mj_contactForce(model, data, k, force)
                normal = max(0., float(force[0]))
                loads[int(model.geom_bodyid[geom])] += normal
                if normal > 1.0:
                    points.append(c.pos[:2].copy())
        com = data.subtree_com[0].copy()
        velocity = (com - previous_com) / dt
        previous_com = com
        com_speed_sum += float(np.linalg.norm(velocity[:2])) * dt
        outside = outside_distance(com[:2], points)
        if points:
            support_time += dt
            com_outside_cost += (max(0., outside - COM_TOLERANCE)/.10)**2 * dt
        else:
            # Pas d'appui: distance indefinie, cout fixe explicite.
            com_outside_cost += dt
        pelvis_rot = data.xmat[pelvis].reshape(3, 3)
        pelvis_tilt = float(np.degrees(np.arccos(np.clip(pelvis_rot[2,2], -1, 1))))
        pelvis_yaw = float(np.degrees(np.arctan2(pelvis_rot[1,0], pelvis_rot[0,0])))
        yaw_rate = ((pelvis_yaw - previous_yaw + 180.) % 360. - 180.) / dt
        previous_yaw = pelvis_yaw
        pelvis_tilt_sum += pelvis_tilt * dt
        pelvis_cost += (max(0., pelvis_tilt - PELVIS_LIMIT)/10.)**2 * dt
        # Point de capture approxime: pendule inverse a hauteur instantanee.
        # Vitesse du COM estimee par difference finie, pas une mesure exacte.
        speed = float(np.linalg.norm(velocity[:2]))
        omega = np.sqrt(abs(float(model.opt.gravity[2])) / max(.30, float(com[2])))
        capture = com[:2] + velocity[:2] / max(omega, 1e-6)
        capture_out = outside_distance(capture, points)
        supported = bool(points) and sum(loads.values()) >= .20 * float(model.body_mass.sum()) * abs(float(model.opt.gravity[2]))
        stable = (not terminated and tilt <= 20 and height <= .20
                  and supported and outside <= .05 and capture_out <= .08 and speed <= .25)
        quality = balance_quality(tilt, pelvis_tilt, height, outside, capture_out,
                                  speed, sum(loads.values())/weight, supported, terminated)
        soft_balance_s += quality * dt
        support.update((loads[left], loads[right]), weight, stable, dt)
        yaw_cost += (max(0., abs(yaw_rate)-45.)/90.)**2 * dt
        risk = (not terminated and supported and (outside > .08 or capture_out > .12))
        recovery.update(risk, stable, dt, tick * dt)
        positions = data.xpos[[left, right]].copy()
        step.update(positions, (left in contacts, right in contacts),
                    (loads[left], loads[right]), weight, capture, risk, stable,
                    dt, tick*dt, terminated, speed, pelvis_tilt, yaw_rate, supported)
        capture_cost += (min(1., max(0., capture_out - .08)) if supported else .20) * dt
        if stable:
            stable_time += dt
            streak += dt
            longest = max(longest, streak)
        else:
            streak = 0.0
        if trace is not None:
            torso_rot = data.xmat[torso].reshape(3, 3)
            relative = pelvis_rot.T @ torso_rot
            relative_angle = np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1)))
            trace.append(dict(time_s=tick*dt, stable=int(stable), terminated=int(terminated),
                torso_tilt_deg=tilt, pelvis_tilt_deg=float(np.degrees(np.arccos(np.clip(pelvis_rot[2,2], -1, 1)))),
                pelvis_yaw_deg=float(np.degrees(np.arctan2(pelvis_rot[1,0], pelvis_rot[0,0]))),
                torso_pelvis_angle_deg=float(relative_angle),
                abdomen_y_deg=angles[0], abdomen_x_deg=angles[1], abdomen_z_deg=angles[2],
                abdomen_y_rad_s=speeds[0], abdomen_x_rad_s=speeds[1], abdomen_z_rad_s=speeds[2],
                com_x=com[0], com_y=com[1], com_z=com[2],
                com_vx=velocity[0], com_vy=velocity[1], com_vz=velocity[2],
                support_points=len(points), com_outside_m=outside,
                left_x=positions[0,0], left_y=positions[0,1], left_z=positions[0,2],
                right_x=positions[1,0], right_y=positions[1,1], right_z=positions[1,2],
                capture_x=capture[0], capture_y=capture[1],
                torso_yaw_deg=float(np.degrees(np.arctan2(torso_rot[1,0], torso_rot[0,0]))),
                step_stage=step.stage, corrective_steps=step.count,
                left_steps=step.side_count[0], right_steps=step.side_count[1],
                left_swing_progress=step.side_swing[0], right_swing_progress=step.side_swing[1],
                left_support_streak=support.longest[0], right_support_streak=support.longest[1],
                left_loaded_s=support.loaded[0], right_loaded_s=support.loaded[1],
                swing_progress=step.swing_progress, landing_progress=step.landing_progress, recovery_progress=step.recovery_progress,
                post_quality=step.post_quality, post_loaded_s=step.post_loaded_s,
                post_speed_score=step.post_speed_score, post_pelvis_score=step.post_pelvis_score,
                pelvis_yaw_rate_deg_s=yaw_rate,
                pelvis_lateral_deg=float(np.degrees(np.arctan2(pelvis_rot[2,1], pelvis_rot[2,2]))),
                pelvis_forward_deg=float(np.degrees(np.arctan2(-pelvis_rot[2,0], np.hypot(pelvis_rot[2,1], pelvis_rot[2,2])))),
                height_error_m=height, balance_quality=quality, soft_balance_s=soft_balance_s,
                capture_outside_m=capture_out, risk=int(risk), recovery_active=int(recovery.active),
                recovery_count=recovery.count,
                left_normal_N=loads[left], right_normal_N=loads[right],
                left_contact=int(left in contacts), right_contact=int(right in contacts)))
            for name, q, v in zip(leg_names, leg_qadr, leg_vadr):
                trace[-1][name + "_deg"] = float(np.degrees(data.qpos[q]))
                trace[-1][name + "_rad_s"] = float(data.qvel[v])
        if terminated or truncated:
            break

    duration = tick * dt
    # Validation debout: essai complet, 95% stable au total et
    # au moins 9 secondes stables consecutives. Aucun pas obligatoire.
    passed = (tick == MAX_STEPS and not terminated and duration >= 10. - 1e-9
              and stable_time >= .95*duration - 1e-9 and streak >= 9. - 1e-9)
    fitness = (200 * duration + 200 * stable_time + 250 * longest
               - 2 * tilt_sum - 100 * height_error - 10 * drift
               - 15 * angular_motion - .5 * energy - 300 * int(terminated))
    baseline_fitness = fitness  # Base 002G, non comparable aux anciens scores.
    fitness -= ANGLE_WEIGHT * spine_angle_cost + SPEED_WEIGHT * spine_speed_cost
    fitness_001B = fitness  # Etape intermediaire 002G; nom historique conserve.
    fitness -= COM_WEIGHT * com_outside_cost + PELVIS_WEIGHT * pelvis_cost
    # Bonus borne: ne pas encourager les pertes d'equilibre repetees.
    # Pas de bonus pour provoquer une perte d equilibre.
    fitness += 300 * int(passed) - 30 * capture_cost - 15 * yaw_cost
    return (fitness, duration, stable_time, longest, tilt_sum / duration,
            height_error, drift, angular_motion, contact_time, terminated,
            spine_angle_cost, spine_speed_cost, baseline_fitness, fitness_001B,
            com_outside_cost, pelvis_cost, pelvis_tilt_sum / duration,
            support_time, com_speed_sum / duration, recovery.risk_time, recovery.count,
             recovery.first_recovery, capture_cost, streak, step.stage, step.count, step.bonus, step.swing_progress, step.landing_progress, step.recovery_progress, step.post_quality, step.post_loaded_s, step.post_speed_score, step.post_pelvis_score, *step.side_count, *step.side_swing, *support.longest, *support.loaded, yaw_cost, soft_balance_s, passed)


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
    parser.add_argument('--experience', default='foundation_002G')
    parser.add_argument('--seed-genome', action='append', help='Genome relatif a experiences; option repetable')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--diagnostic', action='store_true', help='Evalue les genomes sans entrainement')
    args = parser.parse_args()
    if min(args.generations, args.workers) < 1:
        parser.error('generations et workers doivent etre positifs')
    if args.diagnostic:
        env = gym.make('Humanoid-v5')
        try:
            brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
            for name in args.seed_genome or DEFAULT_SEEDS:
                trace = []
                result = evaluate(env, brain, np.load(BASE_DIR / name, allow_pickle=False), trace)
                print(name, flush=True)
                for key, value in zip(FIELDS, result):
                    print(f'  {key}: {value}')
                # Diagnostic hors du dossier de run pour ne pas bloquer le lancement neuf.
                dest = BASE_DIR / (args.experience + '_diagnostics')
                dest.mkdir(parents=True, exist_ok=True)
                path = dest / (name.replace('/', '__').removesuffix('.npy') + '.csv')
                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(trace[0]))
                    writer.writeheader()
                    writer.writerows(trace)
                print(f'  CSV: {path}')
        finally:
            env.close()
        return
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
            paths = args.seed_genome or DEFAULT_SEEDS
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
                csv.writer(f).writerow(('generation', 'average_score', *FIELDS, 'diversity', 'unique_genomes', 'median_score', 'p90_score', 'stagnation', 'best_origin', 'new_record', 'record_origin', 'max_step_stage', 'max_corrective_steps', 'stage0_count', 'stage1_count', 'stage2_count', 'stage3_count', 'stage4_count', 'max_swing_progress', 'max_landing_progress', 'max_recovery_progress', 'max_post_quality', 'recovery_champion_progress', 'recovery_champion_post_quality', 'recovery_champion_loaded_s', 'max_left_steps', 'max_right_steps', 'bilateral_support_min_s', 'max_survival_s', 'max_continuous_s', 'max_soft_balance_s'))
            start = 1
        if args.workers > 1:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=init_worker)
        start_time = time.monotonic()
        print(f'Foundation 002G | Population {POPULATION_SIZE} | Workers {args.workers}')
        for generation in range(start, args.generations + 1):
            results = (pool.map(evaluate_worker, population, chunksize=1) if pool
                       else [evaluate(env, brain, g) for g in population])
            scores = np.array([r[0] for r in results])
            if not np.all(np.isfinite(scores)):
                raise RuntimeError('fitness non finie')
            best = max(range(len(results)), key=lambda i: objective(results[i], 'balance'))
            r = results[best]
            np.save(directory / f'generation_{generation:03d}.npy', population[best])
            eligible = [i for i, result in enumerate(results) if result[-1]]
            if eligible:
                winner = max(eligible, key=lambda i: scores[i])
                np.save(directory / 'standing_validated.npy', population[winner])
            spread, unique = diversity(population)
            median, p90 = np.percentile(scores, [50, 90])
            best_origin = origins[best]
            new_record = bool(r[3] > record + 1e-9)
            if new_record:
                record = float(r[3])
                stagnation = 0
            else:
                stagnation += 1
            # Archive des champions de selection et des diagnostics, a chaque generation.
            for group in ('balance', 'survival', 'soft_balance', 'posture', 'recovery', 'bilateral'):
                idx = max(range(len(results)), key=lambda i: objective(results[i], group))
                if group != 'balance':
                    dest = directory / group
                    dest.mkdir(exist_ok=True)
                    np.save(dest / f'generation_{generation:03d}.npy', population[idx])
            counts = [sum(x[24] == stage for x in results) for stage in range(5)]
            maxima = (max(x[24] for x in results), max(x[25] for x in results), *counts,
                      max(x[27] for x in results), max(x[28] for x in results), max(x[29] for x in results))
            rec_idx = max(range(len(results)), key=lambda i: objective(results[i], 'recovery'))
            rec = results[rec_idx]
            raw_idx = max(range(len(results)), key=lambda i: (results[i][25] > 0, results[i][29], results[i][0]))
            raw_dir = directory / 'recovery_raw'
            raw_dir.mkdir(exist_ok=True)
            np.save(raw_dir / f'generation_{generation:03d}.npy', population[raw_idx])
            if results[raw_idx][25] > 0:
                np.save(directory / 'step_recovery_validated.npy', population[raw_idx])
            extra = (max(x[30] for x in results), rec[29], rec[30], rec[31])
            bi = results[max(range(len(results)), key=lambda i: objective(results[i], 'bilateral'))]
            side_metrics = (max(x[34] for x in results), max(x[35] for x in results),
                            min(bi[38], bi[39]), max(x[1] for x in results), max(x[3] for x in results), max(x[43] for x in results))
            population, origins = specialized_generation(ga, population, results, stagnation)
            with history.open('a', newline='') as f:
                csv.writer(f).writerow((generation, float(scores.mean()), *r, spread, unique, median, p90, stagnation, best_origin, new_record, best_origin if new_record else '', *maxima, *extra, *side_metrics))
            rng = np.random.get_state()
            tmp = directory / 'checkpoint.tmp.npz'
            np.savez(tmp, population=np.array(population), generation=generation,
                     origins=np.array(origins), record=record, stagnation=stagnation,
                     rng_keys=rng[1], rng_pos=rng[2], rng_gauss=rng[3], rng_cached=rng[4])
            tmp.replace(checkpoint)
            print(f'Gen {generation:04d} | Fitness {r[0]:.2f} | Survie {r[1]:.2f}s '
                  f'| Stable {r[2]:.2f}s | Stable continu {r[3]:.2f}s '
                  f'| Torse {r[4]:.1f} deg | Deux appuis {r[8]:.2f}s '
                  f'| Dos {r[10]:.2f} | Vitesse dos {r[11]:.2f} '
                  f'| COM cout {r[14]:.2f} | Bassin {r[16]:.1f} deg | Appui porteur {r[17]:.2f}s '
                  f'| Diversite {spread:.6f} | Uniques {unique} | Mediane {median:.2f} | P90 {p90:.2f} '
                  f'| Record stable {record:.3f}s | Stagnation {stagnation} | Origine {best_origin} | Record {new_record} '
                  f'| Risque {r[19]:.2f}s | Recuperations {r[20]} | Stable final {r[23]:.2f}s | Etape pas {r[24]} | Pas correctifs {r[25]} | Bonus pas {r[26]} | Max etape POP {maxima[0]} | Distribution {counts} | Max pas POP {maxima[1]} | Progres swing {maxima[-3]:.3f} | Recup max {maxima[-1]*450:.0f}/450ms | Qualite post {extra[0]:.3f} | Appui recup {rec[31]:.3f}s | Pas G/D max {side_metrics[0]}/{side_metrics[1]} | Appui bilateral min {side_metrics[2]:.3f}s | Survie max {side_metrics[3]:.3f}s | Stable max {side_metrics[4]:.3f}s | Qualite equilibre max {side_metrics[5]:.3f}s-eq | Valides {len(eligible)} | Temps {time.monotonic()-start_time:.1f}s', flush=True)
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
