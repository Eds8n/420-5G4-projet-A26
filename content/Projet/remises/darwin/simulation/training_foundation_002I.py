"""DARWIN 002I: comparaison de largeur neuronale sans assistance."""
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

DEFAULT_SEEDS = ['foundation_002F/generation_500.npy',
                 'foundation_002F/survival/generation_500.npy']
OPTIONAL_SEEDS = ['foundation_001D/generation_236.npy',
                  'foundation_002/generation_291.npy',
                  'foundation_002D/recovery/generation_167.npy']
ISLANDS = ('balance', 'survival', 'soft_balance', 'balance')
LEVELS = (0., .15, .30, .60)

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


def _evaluate(env, brain, genome, trace=None, assistance=0.):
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
    target_com = previous_com.copy()
    data.xfrc_applied[:] = 0.
    spatial_velocity = np.zeros(6)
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
        # Force horizontale et couple de redressement, sans soutien vertical.
        if assistance > 0.:
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY,
                                     torso, spatial_velocity, 0)
            f = weight * (1.5*(target_com[:2]-data.subtree_com[0,:2])
                          - .45*data.qvel[:2])
            t = weight * (.45*np.cross(data.xmat[torso].reshape(3,3)[:,2], [0.,0.,1.])[:2]
                          - .08*spatial_velocity[:2])
            data.xfrc_applied[pelvis,:2] = assistance * bounded(f, .25*weight)
            data.xfrc_applied[torso,3:5] = assistance * bounded(t, .20*weight)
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
            trace.append(dict(assistance=assistance, time_s=tick*dt, stable=int(stable), terminated=int(terminated),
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


def bounded(vector, limit):
    return vector * min(1., limit/max(float(np.linalg.norm(vector)), 1e-12))


def evaluate(env, brain, genome, trace=None, assistance=0.):
    try:
        return _evaluate(env, brain, genome, trace, assistance)
    finally:
        env.unwrapped.data.xfrc_applied[:] = 0.


def init_worker(hidden):
    global worker_env, worker_brain
    worker_env = gym.make('Humanoid-v5')
    worker_brain = NeuralNetwork(worker_env.observation_space.shape[0], worker_env.action_space.shape[0], hidden_size=hidden)


def evaluate_worker(task):
    genome, level = task
    return evaluate(worker_env, worker_brain, genome, assistance=level)


def leg_indices(model, brain):
    # Mapping par nom de joint, pas par position supposee des actionneurs.
    ids = []
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i,0])) or ''
        if any(k in name for k in ('hip', 'knee', 'ankle')):
            ids.append(i)
    if not ids or brain.w2.shape[1] != model.nu:
        raise ValueError('Mapping des actionneurs incompatible')
    offset = brain.w1.size + brain.b1.size
    return np.array([offset + h*model.nu+i for h in range(brain.w2.shape[0]) for i in ids]
                    + [offset+brain.w2.size+i for i in ids]), ids


def mutate_leg(parent, indices, rate=.08, strength=.025):
    child = parent.copy()
    chosen = indices[np.random.random(len(indices)) < rate]
    if not len(chosen):
        chosen = np.random.choice(indices, 1)
    child[chosen] += np.random.normal(0., strength, len(chosen))
    return child


def next_island(ga, pop, free, assisted, group, indices):
    # Trois elites autonomes + deux elites de curriculum, dedoublonnees.
    elite_ids = [max(range(50), key=lambda i: objective(free[i], g))
                 for g in ('balance', 'survival', 'soft_balance')]
    ranked = sorted(range(50), key=lambda i: objective(assisted[i], group), reverse=True)
    children, seen = [], set()
    for i in elite_ids + ranked[:2]:
        key = pop[i].tobytes()
        if key not in seen:
            children.append(pop[i].copy()); seen.add(key)
    parents, seen = [], set()
    for i in ranked:
        key = pop[i].tobytes()
        if key not in seen:
            parents.append(pop[i]); seen.add(key)
        if len(parents) == 12:
            break
    while len(children) < 45:
        j = len(children)
        parent = parents[np.random.randint(min(4, len(parents)) if j%2==0 else len(parents))]
        if j%3 == 0:
            child = mutate_leg(parent, indices)
        else:
            _, rate, strength = ga.MUTATIONS[(j//3)%4]
            child = ga.mutate(parent, rate, strength)
        children.append(child)
    return children + [ga.create_random_genome(pop[0].size) for _ in range(5)]


def curriculum(level, age, successes, passed):
    if level == 0:
        return 0, 0, 0
    age += 1
    successes = successes+1 if passed else 0
    # Reduction forcee apres 30 generations pour tester le transfert autonome.
    return (level-1, 0, 0) if successes >= 3 or age >= 30 else (level, age, successes)


def expand_genome(genome, inputs, outputs, hidden):
    """Agrandit le reseau sans modifier sa politique initiale.
    Les nouveaux neurones ont des entrees aleatoires et des sorties nulles.
    """
    genome = np.asarray(genome, dtype=float)
    unit = inputs + outputs + 1
    old, remainder = divmod(genome.size - outputs, unit)
    if genome.ndim != 1 or remainder or old < 1 or old > hidden:
        raise ValueError('Architecture du genome incompatible')
    if old == hidden:
        return genome.copy()
    a = inputs * old
    b = a + old
    c = b + old * outputs
    w1 = np.random.normal(0., .05, (inputs, hidden))
    w1[:, :old] = genome[:a].reshape(inputs, old)
    b1 = np.zeros(hidden); b1[:old] = genome[a:b]
    w2 = np.zeros((hidden, outputs)); w2[:old] = genome[b:c].reshape(old, outputs)
    return np.concatenate((w1.ravel(), b1, w2.ravel(), genome[c:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--experience')
    parser.add_argument('--hidden', type=int, choices=(16,32,64), default=32)
    parser.add_argument('--view-genome', help='Chemin relatif a experiences, ou chemin absolu')
    parser.add_argument('--seed-genome', action='append')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--diagnostic', action='store_true')
    args = parser.parse_args()
    if min(args.generations,args.workers)<1: parser.error('generations et workers positifs requis')
    args.experience = args.experience or f'foundation_002I_h{args.hidden}'
    directory = BASE_DIR / args.experience
    checkpoint = directory/'checkpoint.npz'
    history = directory/'history.csv'
    np.random.seed(SEED)
    env = gym.make('Humanoid-v5', render_mode='human' if args.view_genome else None)
    pool = None
    try:
        brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0], hidden_size=args.hidden)
        print(f'Architecture: {brain.input_size} -> {args.hidden} -> {brain.output_size} | Genes {brain.get_genome().size}', flush=True)
        if args.view_genome:
            g = np.load(BASE_DIR / args.view_genome, allow_pickle=False)
            r = evaluate(env, brain, g)
            print(dict(zip(FIELDS, r)))
            return
        ga = GeneticAlgorithm()
        indices, actuators = leg_indices(env.unwrapped.model, brain)
        print('Actionneurs jambes:', actuators, '| Genes cibles:', len(indices), flush=True)
        if args.diagnostic or not args.resume:
            names = args.seed_genome or DEFAULT_SEEDS + [n for n in OPTIONAL_SEEDS if (BASE_DIR/n).is_file()]
            seeds = []
            for name in names:
                path = BASE_DIR/name
                if not path.is_file(): parser.error(f'genome introuvable: {path}')
                g = np.load(path, allow_pickle=False)
                if g.ndim != 1 or not np.isfinite(g).all(): parser.error(f'genome invalide: {path}')
                seeds.append(expand_genome(g, brain.input_size, brain.output_size, args.hidden))
            if len(seeds)>45: parser.error('45 graines maximum')
        if args.diagnostic:
            dest = BASE_DIR/(args.experience+'_diagnostics'); dest.mkdir(parents=True, exist_ok=True)
            for name,g in zip(names,seeds):
                for level in (0.,):
                    trace=[]; r=evaluate(env,brain,g,trace,level)
                    print(f'{name} | Aide {level:.2f} | Survie {r[1]:.3f}s | Stable {r[3]:.3f}s | Qualite {r[43]:.3f} | Critere atteint {r[-1]}',flush=True)
                    with (dest/(name.replace('/','__').removesuffix('.npy')+f'__aide_{level:.2f}.csv')).open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=list(trace[0])); w.writeheader(); w.writerows(trace)
            return
        if args.resume:
            if not checkpoint.is_file(): parser.error('checkpoint introuvable')
            with np.load(checkpoint,allow_pickle=False) as state:
                pop=state['population'].copy(); levels=state['levels'].tolist(); ages=state['ages'].tolist(); successes=state['successes'].tolist(); start=int(state['generation'])+1
                np.random.set_state(('MT19937',state['rng_keys'],int(state['rng_pos']),int(state['rng_gauss']),float(state['rng_cached'])))
            if pop.shape != (4,50,brain.get_genome().size) or any(levels): parser.error('checkpoint incompatible avec cette architecture sans aide')
            with history.open(newline='') as f: rows=list(csv.reader(f))
            with history.open('w',newline='') as f: csv.writer(f).writerows(rows[:1]+[r for r in rows[1:] if int(r[0])<start])
        else:
            if directory.exists(): parser.error('experience existante: utiliser --resume')
            directory.mkdir(parents=True)
            for group in ('survival','soft_balance','founders'): (directory/group).mkdir()
            for i,g in enumerate(seeds): np.save(directory/'founders'/f'seed_{i:02d}.npy',g)
            pop=[]
            for k in range(4):
                island=[g.copy() for g in seeds]
                while len(island)<45:
                    g=seeds[np.random.randint(len(seeds))]; j=len(island)
                    island.append(mutate_leg(g,indices) if j%3==0 else ga.mutate(g,.005 if j%2 else .02,.005 if j%2 else .02))
                island.extend(ga.create_random_genome(seeds[0].size) for _ in range(5)); pop.append(island)
            pop=np.asarray(pop); levels=[0,0,0,0]; ages=[0]*4; successes=[0]*4; start=1
            with history.open('w',newline='') as f: csv.writer(f).writerow(['generation','island','assistance','free_survival_max','free_stable_max','free_soft_max','assisted_survival_max','assisted_stable_max','assisted_passes','free_passes'])
        if args.workers>1: pool=mp.get_context('spawn').Pool(args.workers,initializer=init_worker,initargs=(args.hidden,))
        def run(tasks):
            return pool.map(evaluate_worker,tasks,chunksize=1) if pool else [evaluate(env,brain,g,assistance=a) for g,a in tasks]
        clock=time.monotonic()
        for generation in range(start,args.generations+1):
            flat=pop.reshape(200,-1); free=run([(g,0.) for g in flat]); assisted=list(free)
            for k,l in enumerate(levels):
                if l: assisted[k*50:(k+1)*50]=run([(g,LEVELS[l]) for g in pop[k]])
            if not np.isfinite(np.asarray(free,dtype=float)).all() or not np.isfinite(np.asarray(assisted,dtype=float)).all(): raise RuntimeError('mesure non finie')
            for group in ('balance','survival','soft_balance'):
                i=max(range(200),key=lambda i:objective(free[i],group)); dest=directory if group=='balance' else directory/group
                np.save(dest/f'generation_{generation:03d}.npy',flat[i])
            valid=[i for i,r in enumerate(free) if r[-1]]
            if valid: np.save(directory/'standing_validated.npy',flat[max(valid,key=lambda i:objective(free[i],'balance'))])
            rows=[]; children=[]; summaries=[]
            for k,l in enumerate(levels):
                f=free[k*50:(k+1)*50]; a=assisted[k*50:(k+1)*50]
                rows.append([generation,k,LEVELS[l],max(r[1] for r in f),max(r[3] for r in f),max(r[43] for r in f),max(r[1] for r in a),max(r[3] for r in a),sum(r[-1] for r in a),sum(r[-1] for r in f)])
                children.append(next_island(ga,pop[k],f,a,ISLANDS[k],indices))
                summaries.append(f'I{k+1} aide={LEVELS[l]:.2f} survie={rows[-1][6]:.3f}s stable={rows[-1][7]:.3f}s')

            pop=np.asarray(children)
            with history.open('a',newline='') as f: csv.writer(f).writerows(rows)
            rng=np.random.get_state(); tmp=directory/'checkpoint.tmp.npz'
            np.savez(tmp,population=pop,generation=generation,levels=levels,ages=ages,successes=successes,rng_keys=rng[1],rng_pos=rng[2],rng_gauss=rng[3],rng_cached=rng[4]); tmp.replace(checkpoint)
            print(f'Gen {generation:04d} | SANS AIDE Survie max {max(r[1] for r in free):.3f}s | Stable max {max(r[3] for r in free):.3f}s | Qualite max {max(r[43] for r in free):.3f} | Valides {len(valid)} | '+ ' | '.join(summaries)+f' | Temps {time.monotonic()-clock:.1f}s',flush=True)
            if valid: break
    except KeyboardInterrupt:
        print('Interruption: dernier checkpoint complet conserve.')
    finally:
        if pool: pool.terminate(); pool.join()
        env.close()


if __name__=='__main__':
    main()
