"""Cost study: share a value computed by several terms within one policy step.

The cache is switched on in ProfFinalEnv.step before super().step(), so it is
on for the whole step, including action processing and the physics substeps,
and it is switched off inside _reset_idx. Switching it on or off empties it.
Entries are keyed by (common_step_counter, _sim_step_counter); the stamp
changes at every physics substep and once more after the substep loop, so a
value is reused only by reads at the same stamp. In GoalSpawn-v6 the readers
are termination and reward terms, which ManagerBasedRLEnv.step runs back to
back after the substep loop at one stamp, with no simulator write between
them. Reuse would be wrong if a read at the same stamp followed code that
writes simulator state without changing a counter (for example an interval
event followed by an observation term reading a cached key; GoalSpawn-v6 has
neither).
Callers receive a clone, so in-place use by one term cannot reach another.
"""


def step_cached(env, key, compute):
    if not getattr(env, '_cost_step_cache_on', False):
        return compute()
    stamp = (env.common_step_counter, env._sim_step_counter)
    cache = env.__dict__.get('_cost_step_cache')
    if cache is None or cache.get('_stamp') != stamp:
        cache = {'_stamp': stamp}
        env._cost_step_cache = cache
    if key not in cache:
        cache[key] = compute()
    return cache[key].clone()


def set_step_cache(env, on):
    env._cost_step_cache_on = on
    env._cost_step_cache = None
