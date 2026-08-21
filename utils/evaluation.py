from collections import defaultdict

import jax
import numpy as np
from tqdm import trange


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    """Helper function to split the random number generator key before each call to the function."""

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)




def _parse_eval_values(value):
    if isinstance(value, str):
        text = value.strip()
        if text.startswith('[') and text.endswith(']'):
            text = text[1:-1]
        if ',' in text:
            return [v.strip() for v in text.split(',') if v.strip()]
        return [text]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _with_config_value(config, key, value):
    try:
        new_config = config.copy()
    except AttributeError:
        new_config = dict(config)
    try:
        new_config[key] = value
    except Exception:
        new_config = dict(config)
        new_config[key] = value
    return new_config


def _eval_setting_grid(config):
    if config is None:
        return [('', {})]
    try:
        eval_num_samples = config['eval_num_samples']
    except KeyError:
        return [('', {})]
    try:
        q_infer_steps = config['q_infer_steps']
    except KeyError:
        q_infer_steps = 0
    sample_values = _parse_eval_values(eval_num_samples)
    step_values = _parse_eval_values(q_infer_steps)
    settings = []
    for samples in sample_values:
        for steps in step_values:
            suffix = f'eval_samples_{samples}_qsteps_{steps}'
            settings.append((suffix, {'eval_num_samples': samples, 'q_infer_steps': steps}))
    return settings


def _replace_agent_config(agent, overrides):
    if not overrides:
        return agent
    config = agent.config
    for key, value in overrides.items():
        config = _with_config_value(config, key, value)
    return agent.replace(config=config)

def evaluate(
    agent,
    env,
    config=None,
    num_eval_episodes=50,
    num_video_episodes=0,
    video_frame_skip=3,
    eval_temperature=0,
):
    """Evaluate the agent in the environment.

    Args:
        agent: Agent.
        env: Environment.
        config: Configuration dictionary.
        num_eval_episodes: Number of episodes to evaluate the agent.
        num_video_episodes: Number of episodes to render. These episodes are not included in the statistics.
        video_frame_skip: Number of frames to skip between renders.
        eval_temperature: Action sampling temperature.

    Returns:
        A tuple containing the statistics, trajectories, and rendered videos.
    """
    eval_settings = _eval_setting_grid(getattr(agent, 'config', config))
    if len(eval_settings) > 1:
        merged_stats = {}
        merged_trajs = []
        merged_renders = []
        for suffix, overrides in eval_settings:
            eval_agent = _replace_agent_config(agent, overrides)
            setting_stats, setting_trajs, setting_renders = evaluate(
                eval_agent,
                env,
                config=config,
                num_eval_episodes=num_eval_episodes,
                num_video_episodes=num_video_episodes,
                video_frame_skip=video_frame_skip,
                eval_temperature=eval_temperature,
            )
            merged_stats.update({f'{suffix}/{k}': v for k, v in setting_stats.items()})
            merged_trajs.extend(setting_trajs)
            merged_renders.extend(setting_renders)
        return merged_stats, merged_trajs, merged_renders

    _, overrides = eval_settings[0]
    agent = _replace_agent_config(agent, overrides)
    sample_actions = getattr(agent, 'sample_eval_actions', agent.sample_actions)
    actor_fn = supply_rng(sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    trajs = []
    stats = defaultdict(list)
    renders = []
    for i in range(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = i >= num_eval_episodes

        observation, info = env.reset()
        done = False
        step = 0
        render = []

        while not done:
            action = actor_fn(observations=observation, temperature=eval_temperature)
            action = np.array(action)
            action = np.clip(action, -1, 1)

            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

            if should_render and (step % video_frame_skip == 0 or done):
                frame = env.render().copy()
                render.append(frame)

            transition = dict(
                observation=observation,
                next_observation=next_observation,
                action=action,
                reward=reward,
                done=done,
                info=info,
            )
            add_to(traj, transition)
            observation = next_observation
        if i < num_eval_episodes:
            add_to(stats, flatten(info))
            trajs.append(traj)
        else:
            renders.append(np.array(render))

    for k, v in stats.items():
        stats[k] = np.mean(v)

    return stats, trajs, renders


def inference_time(
    agent,
    batch,
    config=None,
    eval_temperature=0,
):
    import time 
    sample_actions = getattr(agent, 'sample_eval_actions', agent.sample_actions)
    actor_fn = supply_rng(sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    observation = batch['observations'][0]

    for i in range(30000):
        action = actor_fn(observations=observation, temperature=eval_temperature)
        action = np.array(action)
        action = np.clip(action, -1, 1)

        if i == 10000:
            start = time.time()

        if i == 20000:
            delta_time = time.time() - start
            print(f'inference{delta_time}')

    return action
