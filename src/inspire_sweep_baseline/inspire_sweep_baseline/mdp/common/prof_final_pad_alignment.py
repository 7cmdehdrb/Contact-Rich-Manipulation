"""Twelve non-tip pad directions toward the clean visible-part OBB snapshot."""
import json
from pathlib import Path

import torch
from isaaclab.utils.math import quat_apply


TIP_BODIES = ('inspire_thumb_force_sensor_4', 'inspire_index_force_sensor_3',
              'inspire_middle_force_sensor_3', 'inspire_ring_force_sensor_3',
              'inspire_little_force_sensor_3')


def pad_alignment_mean(normals, toward):
    """Bounded cos² mean, with zero contribution for undefined directions."""
    a, b = normals.norm(dim=-1), toward.norm(dim=-1)
    cosine = (normals * toward).sum(-1) / (a * b).clamp_min(1.e-12)
    valid = (a > 1.e-8) & (b > 1.e-8)
    return torch.where(valid, cosine.clamp(-1., 1.).square(), 0.).mean(-1)


def update_pad_alignment(env, rows=slice(None)):
    if not hasattr(env, '_alignment_pad_ids'):
        path = Path(__file__).resolve().parents[2] / 'assets/data/wrench_right_hand/tactile_regions.json'
        pads = [p for p in json.loads(path.read_text())['regions'] if p['name'] not in TIP_BODIES]
        if len(pads) != 12:
            raise ValueError('Pad alignment requires exactly twelve non-tip tactile regions')
        env._alignment_pad_ids = torch.tensor(
            [env.scene['robot'].body_names.index(p['name']) for p in pads], device=env.device)
        offsets = [((p['pad_bounds_m']['min'][0]+p['pad_bounds_m']['max'][0])/2.,
                    (p['pad_bounds_m']['min'][1]+p['pad_bounds_m']['max'][1])/2.,
                    p['pad_bounds_m']['max'][2]) for p in pads]
        env._alignment_pad_offsets = torch.tensor(offsets, device=env.device)
    data = env.scene['robot'].data
    pos = data.body_link_pos_w[rows][:, env._alignment_pad_ids]
    quat = data.body_link_quat_w[rows][:, env._alignment_pad_ids]
    points = pos + quat_apply(quat, env._alignment_pad_offsets.expand(len(pos), -1, -1))
    local_z = torch.zeros_like(points)
    local_z[..., 2] = 1.
    normals = quat_apply(quat, local_z)
    # _snapshot stores the observer's visible fragment before perception noise.
    # Keep its episode-fixed reference; policy noise never changes the reward.
    center = env._obb_target_pos_w[rows]
    env._formation[rows] = pad_alignment_mean(normals, center[:, None]-points)
