"""DARWIN: diagnostic physique d'un genome, sans evolution."""
import argparse
import csv
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
from neural_network import NeuralNetwork

BASE = Path(__file__).resolve().parent


def angles(matrix):
    """Angles roll, pitch, yaw (degres), convention ZYX."""
    r = matrix.reshape(3, 3)
    return np.degrees([np.arctan2(r[2, 1], r[2, 2]),
                       np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0])),
                       np.arctan2(r[1, 0], r[0, 0])])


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


def diagnose(generation, experience, seed, steps, render):
    path = BASE / 'experiences' / experience / f'generation_{generation:03d}.npy'
    if not path.is_file():
        raise FileNotFoundError(path)
    env = gym.make('Humanoid-v5', render_mode='human' if render else None)
    try:
        obs, _ = env.reset(seed=seed)
        m, d = env.unwrapped.model, env.unwrapped.data
        dt = env.unwrapped.dt
        brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
        brain.set_genome(np.load(path, allow_pickle=False))
        torso, pelvis = m.body('torso').id, m.body('pelvis').id
        floor = m.geom('floor').id
        feet = {m.body(f'{side}_foot').id: side for side in ('left', 'right')}
        knees = {side: m.jnt_qposadr[m.joint(f'{side}_knee').id] for side in ('left', 'right')}
        spine = {axis: m.joint(f'abdomen_{axis}').id for axis in 'xyz'}
        mass = m.body_mass.sum()
        weight = mass * np.linalg.norm(m.opt.gravity)
        def center():
            return np.sum(m.body_mass[:, None]*d.xipos, axis=0)/mass
        previous = center()
        origin = d.qpos[:3].copy()
        rows = []
        for tick in range(1, steps+1):
            low, high = env.action_space.low, env.action_space.high
            action = low+(brain.forward(obs)+1)*(high-low)/2
            obs, _, terminated, truncated, _ = env.step(action)
            # Contacts/forces issus du dernier calcul dynamique. Les positions
            # peuvent etre legerement decalees par l'integration MuJoCo.
            loads = dict(left=0., right=0.)
            contacts = dict(left=0, right=0)
            points = []
            other = 0
            for i in range(d.ncon):
                c = d.contact[i]
                if c.geom1 == floor:
                    geom = c.geom2
                elif c.geom2 == floor:
                    geom = c.geom1
                else:
                    continue
                side = feet.get(int(m.geom_bodyid[geom]))
                if side is None:
                    other += 1
                    continue
                contacts[side] += 1
                force = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, force)
                normal = max(0., float(force[0]))
                loads[side] += normal
                if normal > 1e-6:
                    points.append(c.pos[:2].copy())
            com = center()
            velocity = (com-previous)/dt
            previous = com.copy()
            rt = d.xmat[torso].reshape(3, 3)
            rp = d.xmat[pelvis].reshape(3, 3)
            row = dict(time_s=tick*dt, root_height_m=float(d.qpos[2]),
                       height_change_m=float(d.qpos[2]-origin[2]),
                       support_margin_m=support_margin(com[:2], points),
                       support_distance_m=support_distance(com[:2], points),
                       support_hull_vertices=len(hull(points)),
                       left_normal_N=loads['left'], right_normal_N=loads['right'],
                       left_weight_ratio=loads['left']/weight, right_weight_ratio=loads['right']/weight,
                       left_contacts=contacts['left'], right_contacts=contacts['right'],
                       nonfoot_floor_contacts=other, support_points=len(points),
                       torso_tilt_deg=float(np.degrees(np.arccos(np.clip(rt[2,2],-1,1)))),
                       terminated=int(terminated), truncated=int(truncated))
            for prefix, values, axes in [('com',com,'xyz'), ('com_velocity',velocity,'xyz'),
                    ('torso',angles(rt),('roll','pitch','yaw')),
                    ('pelvis',angles(rp),('roll','pitch','yaw')),
                    ('torso_relative_pelvis',angles(rp.T@rt),('roll','pitch','yaw'))]:
                for axis, value in zip(axes, values):
                    row[f'{prefix}_{axis}'] = float(value)
            for side, adr in knees.items():
                row[f'{side}_knee_flex_deg'] = float(-np.degrees(d.qpos[adr]))
            for axis, jid in spine.items():
                row[f'abdomen_{axis}_deg'] = float(np.degrees(d.qpos[m.jnt_qposadr[jid]]))
                row[f'abdomen_{axis}_speed_deg_s'] = float(np.degrees(d.qvel[m.jnt_dofadr[jid]]))
            rows.append(row)
            if terminated or truncated:
                break
        output = BASE / 'diagnostics_v3' / experience
        output.mkdir(parents=True, exist_ok=True)
        target = output / f'generation_{generation:03d}_seed_{seed}.csv'
        with target.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'\nG{generation} | duree {rows[-1]["time_s"]:.3f}s | terminaison {bool(rows[-1]["terminated"])}')
        print(f'Inclinaison maximale du torse : {max(r["torso_tilt_deg"] for r in rows):.1f} deg')
        valid = [r for r in rows if np.isfinite(r['support_margin_m'])]
        outside = [r for r in valid if r['support_margin_m'] < 0]
        if valid:
            print(f'COM hors surface : {len(outside)*dt:.3f}s sur {len(valid)*dt:.3f}s mesurables')
        else:
            print('COM hors surface : indeterminable (aucune surface mesurable)')
        print(f'Distance aux contacts mesurable : {sum(np.isfinite(r["support_distance_m"]) for r in rows)*dt:.3f}s')
        print(f'Surface non mesurable : {(len(rows)-len(valid))*dt:.3f}s')
        print('Dernieres mesures (temps, distance aux contacts, sommets, charges G/D, pitch bassin) :')
        for r in rows[-10:]:
            print(f'{r["time_s"]:.3f}s | {r["support_distance_m"]:.3f}m | {r["support_hull_vertices"]} sommets | {r["left_normal_N"]:.0f}/{r["right_normal_N"]:.0f}N | {r["pelvis_pitch"]:+.1f} deg')
        print(f'CSV : {target}')
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('generations', type=int, nargs='+')
    p.add_argument('--experience', default='foundation_001')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--render', action='store_true')
    a = p.parse_args()
    if a.steps < 1 or min(a.generations) < 1:
        p.error('steps et generations doivent etre positifs')
    for generation in a.generations:
        diagnose(generation, a.experience, a.seed, a.steps, a.render)


if __name__ == '__main__':
    main()
