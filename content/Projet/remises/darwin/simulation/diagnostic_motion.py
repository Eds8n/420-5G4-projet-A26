"""Diagnostic passif : commandes, articulations et appuis, fitness 001C intacte."""
import argparse
import csv
import numpy as np
from training_foundation_001C import evaluate, FIELDS, NeuralNetwork, BASE_DIR, gym, mujoco


class MotionProbe:
    def __init__(self, env):
        self.env = env
        self.unwrapped = env.unwrapped
        self.action_space = env.action_space
        self.model, self.data = self.unwrapped.model, self.unwrapped.data
        self.joints = [(f'{side}_{joint}', self.model.joint(f'{side}_{joint}').id)
                       for side in ('left', 'right') for joint in ('hip_x', 'hip_y', 'hip_z', 'knee')]
        self.floor = self.model.geom('floor').id
        self.feet = {self.model.body(f'{side}_foot').id for side in ('left', 'right')}
        self.foot_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] in self.feet}
        self.action_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or str(i)
                             for i in range(self.model.nu)]

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.rows = []
        self.previous_action = None
        # Axe avant fixe : projection horizontale de l'axe X initial du torse.
        self.forward = self.data.xmat[self.model.body('torso').id].reshape(3, 3)[:2, 0].copy()
        self.forward /= np.linalg.norm(self.forward)
        self.origin = self.data.subtree_com[0, :2].copy()
        self.previous_com = self.origin.copy()
        return result

    def step(self, action):
        result = self.env.step(action)
        data, model = self.data, self.model
        dt = self.unwrapped.dt
        com = data.subtree_com[0, :2].copy()
        x = float((com-self.origin) @ self.forward)
        velocity = float((com-self.previous_com) @ self.forward / dt)
        self.previous_com = com
        points = []
        force = np.zeros(6)
        for k in range(data.ncon):
            c = data.contact[k]
            geom = c.geom2 if c.geom1 == self.floor else c.geom1 if c.geom2 == self.floor else -1
            if geom in self.foot_geoms:
                mujoco.mj_contactForce(model, data, k, force)
                if force[0] > 1.0:
                    points.append(float((c.pos[:2]-self.origin) @ self.forward))
        delta = np.full_like(action, np.nan) if self.previous_action is None else action-self.previous_action
        self.previous_action = action.copy()
        row = dict(com_forward_m=x, com_forward_m_s=velocity,
                   rear_margin_m=x-min(points) if points else np.nan,
                   front_margin_m=max(points)-x if points else np.nan,
                   action_delta_rms=float(np.sqrt(np.mean(delta**2))))
        for i, name in enumerate(self.action_names):
            row[f'action_{i}_{name}'] = float(action[i])
            row[f'delta_{i}_{name}'] = float(delta[i])
        for name, j in self.joints:
            row[f'{name}_deg'] = float(np.degrees(data.qpos[model.jnt_qposadr[j]]))
            row[f'{name}_rad_s'] = float(data.qvel[model.jnt_dofadr[j]])
        self.rows.append(row)
        return result


def summarize(rows, label, joint_names):
    print(f'  {label}:')
    delta = np.array([r['action_delta_rms'] for r in rows])
    if np.isfinite(delta).any():
        print(f'    Variation commandes RMS: {np.sqrt(np.nanmean(delta**2)):.5f} | max {np.nanmax(delta):.5f}')
    for name in joint_names:
        v = np.array([r[f'{name}_rad_s'] for r in rows])
        print(f'    {name}: vitesse RMS {np.sqrt(np.mean(v**2)):.3f} rad/s | max abs {np.max(np.abs(v)):.3f}')
    margin = np.array([r['rear_margin_m'] for r in rows])
    valid = np.isfinite(margin)
    if valid.any():
        print(f'    Marge arriere min {margin[valid].min():.3f} m | hors arriere {100*np.mean(margin[valid]<0):.1f}% des instants avec appui')
    print(f'    Vitesse COM avant min {min(r["com_forward_m_s"] for r in rows):.3f} m/s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('generations', nargs='+', type=int)
    parser.add_argument('--experience', default='foundation_001D')
    args = parser.parse_args()
    directory = BASE_DIR / args.experience
    output = directory / 'diagnostics_motion'
    env = gym.make('Humanoid-v5')
    try:
        probe = MotionProbe(env)
        brain = NeuralNetwork(env.observation_space.shape[0], env.action_space.shape[0])
        output.mkdir(parents=True, exist_ok=True)
        for generation in args.generations:
            genome = np.load(directory / f'generation_{generation:03d}.npy', allow_pickle=False)
            trace = []
            result = dict(zip(FIELDS, evaluate(probe, brain, genome, trace=trace)))
            assert len(trace) == len(probe.rows)
            rows = [{**a, **b} for a,b in zip(trace, probe.rows)]
            path = output / f'generation_{generation:03d}.csv'
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f'G{generation} | Fitness {result["fitness"]:.2f} | Survie {result["duration"]:.3f}s | Stable continu {result["longest_stable"]:.3f}s')
            names = [name for name, _ in probe.joints]
            summarize(rows, 'Simulation complete', names)
            summarize([r for r in rows if r['time_s'] > result['duration']-1.0], 'Derniere seconde', names)
            print(f'  CSV: {path}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
