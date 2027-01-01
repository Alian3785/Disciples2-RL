"""One explicit configuration for the local GTX 1660 Ti, FP32, feedforward PPO."""
from pathlib import Path
from omegaconf import OmegaConf
from stoix.envs.number_grid import MAP
from stoix.envs.number_grid_capital_boss_reward import GAMMA

ROOT = Path(__file__).resolve().parent


def make_config(total_timesteps=5_000_000, seed=42, chunk_updates=10, map_config=None, *, num_envs=250,
                training_seconds=None):
    game_map = MAP if map_config is None else map_config
    if type(num_envs) is not int or num_envs <= 0:
        raise ValueError('num_envs must be a positive number of parallel environments')
    config = OmegaConf.create({
        'arch': {'seed': seed, 'num_envs': num_envs, 'update_batch_size': 1,
                 'num_updates_per_eval': chunk_updates},
        'env': {'env_name': 'number_grid', 'scenario': {'name': f"NumberGrid-{game_map['size']}x{game_map['size']}"},
                'kwargs': {'map_config': game_map}, 'use_cached_auto_reset': True},
        'logger': {'checkpointing': {'load_model': False}},
        'system': OmegaConf.load(ROOT / 'stoix/configs/system/ppo/ff_ppo.yaml'),
        'network': OmegaConf.load(ROOT / 'stoix/configs/network/mlp.yaml'),
    })
    config.system.rollout_length = 100
    config.system.num_minibatches = 10
    if game_map.get('reward_profile') in ('capital_boss_potential', 'capital_map_clearance'):
        config.system.gamma = GAMMA
    if game_map.get('target_rewards') is not None:
        if game_map['target_rewards']['gamma'] != config.system.gamma:
            raise ValueError('Target shaping gamma must equal the PPO discount')
    config.network.actor_network.pre_torso.layer_sizes = [128, 128]
    config.network.critic_network.pre_torso.layer_sizes = [128, 128]
    config.network.actor_network.pre_torso.activation = 'tanh'
    config.network.critic_network.pre_torso.activation = 'tanh'
    batch_steps = config.arch.num_envs * config.system.rollout_length
    if training_seconds is not None:
        if total_timesteps is not None or not 0 < training_seconds < float('inf'):
            raise ValueError('Specify either a positive duration or a step budget')
        # One complete rollout + PPO update is the smallest safe stopping point.
        config.arch.training_seconds = training_seconds
        config.arch.num_updates_per_eval = 1
        config.arch.num_updates = None
    else:
        if total_timesteps <= 0 or total_timesteps % (batch_steps * chunk_updates):
            raise ValueError(f'total_timesteps must be a positive multiple of {batch_steps * chunk_updates}')
        config.arch.num_updates = total_timesteps // batch_steps
    config.arch.total_timesteps = total_timesteps
    config.arch.total_num_envs = config.arch.num_envs
    return config
