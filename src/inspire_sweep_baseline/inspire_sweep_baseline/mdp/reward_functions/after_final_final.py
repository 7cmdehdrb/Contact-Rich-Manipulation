"""Use the episode's initial direction even if the object crosses its goal."""
import torch

from .prof_revision import finger_reaching, reaching


def direction_reaching(env, pull_scale):
    value = reaching(env)
    return torch.where(env._pull_episode, value * pull_scale, value)


def pull_finger_reaching(env):
    return finger_reaching(env) * env._pull_episode
