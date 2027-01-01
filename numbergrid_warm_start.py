"""Validated weights-only continuation; optimizer and episodes start afresh."""
import hashlib
import json
from pathlib import Path


def _source_changes(hashes, changed, root):
    return {name: dict(before=hashes[name], after=hashlib.sha256((root / name).read_bytes()).hexdigest())
            for name in changed}


def _reward_transfer(manifest_path, checkpoint_hash, old_map, game_map, hashes, changed, root):
    """Accept recorded migrations with the same policy input and action layouts."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('checkpoint_sha256') != checkpoint_hash:
        raise ValueError('Reward transfer manifest does not identify this checkpoint')
    if manifest.get('kind') == 'capital-guardian-progress-transfer':
        if (old_map.get('reward_profile') != 'capital_map_clearance'
                or old_map.get('capital_boss_reward_version') != 10
                or game_map != {**old_map, 'capital_boss_reward_version': 11}):
            raise ValueError('Guardian progress transfer requires an exact 10 to 11 reward update')
        expected = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_clearance_reward.py'}
        if set(changed) != expected or _source_changes(hashes, changed, root) != manifest.get('source_changes'):
            raise ValueError('Guardian progress source hashes differ from the reviewed manifest')
        return dict(manifest=str(Path(manifest_path).resolve()), **manifest)
    if manifest.get('kind') == 'capital-guardian-preparation-transfer':
        version = old_map.get('capital_boss_reward_version')
        if (old_map.get('reward_profile') != 'capital_boss_potential'
                or version not in (5, 6)
                or game_map != {**old_map, 'capital_boss_reward_version': version + 1}):
            raise ValueError('Guardian preparation transfer requires an exact 5 to 6 or 6 to 7 reward update')
        allowed = {'stoix/envs/number_grid.py'}
        if version == 5:
            allowed |= {'stoix/envs/number_grid_potions.py', 'stoix/envs/number_grid_metrics.py',
                        'stoix/envs/number_grid_capital_boss_reward.py', 'stoix/envs/number_grid_capital_training.py'}
        else:
            allowed.add('stoix/envs/number_grid_guardian_preparation.py')
        if set(changed) - allowed:
            raise ValueError(f'Unrelated source changes in guardian preparation transfer: {changed}')
        if _source_changes(hashes, changed, root) != manifest.get('source_changes'):
            raise ValueError('Guardian preparation source hashes differ from the reviewed manifest')
        new_source = root / 'stoix/envs/number_grid_guardian_preparation.py'
        if hashlib.sha256(new_source.read_bytes()).hexdigest() != manifest.get('preparation_source_sha256'):
            raise ValueError('Guardian preparation implementation differs from the reviewed manifest')
        return dict(manifest=str(Path(manifest_path).resolve()), **manifest)
    map_changes = {key: dict(before=old_map.get(key), after=game_map.get(key))
                   for key in old_map.keys() | game_map.keys() if old_map.get(key) != game_map.get(key)}
    if map_changes != manifest.get('map_changes'):
        raise ValueError('Transfer map changes differ from the reviewed manifest')
    kind = manifest.get('kind')
    if kind == 'reward-objective-transfer':
        if set(map_changes) - {'name', 'optional_enemies', 'target_rewards'} or not game_map.get('target_rewards'):
            raise ValueError('Reward transfer changes something other than recorded rewards/goals')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_casting.py', 'numbergrid_config.py',
                   'stoix/envs/number_grid_target_rewards.py'}
        new_source = 'stoix/envs/number_grid_target_rewards.py'
        if manifest.get('target_reward_source_sha256') != hashlib.sha256((root / new_source).read_bytes()).hexdigest():
            raise ValueError('Target reward implementation differs from the reviewed manifest')
    elif kind == 'capital-guardian-transfer':
        if (game_map.get('campaign_objective') != 'capital_guardian'
                or not game_map.get('name', '').endswith('-default-capital')
                or set(map_changes) != {'capital_guardian_auto_invulnerability', 'capital_guardian_per_round_reward'}
                or game_map['capital_guardian_auto_invulnerability'] is not True
                or not game_map['capital_guardian_per_round_reward'] > 0):
            raise ValueError('Capital transfer requires the recorded guardian potion and per-round reward changes')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_training.py',
                   'stoix/envs/number_grid_metrics.py', 'stoix/envs/number_grid_potions.py'}
    elif kind == 'capital-guardian-clearance-entry-transfer':
        if (old_map.get('reward_profile') != 'capital_map_clearance'
                or not old_map.get('name', '').endswith('-default-capital-2')
                or map_changes != {
                    'capital_guardian_battle_reward': dict(before=10.0, after=None),
                    'capital_guardian_battle_min_defeated': dict(before=71, after=None),
                    'capital_guardian_first_battle_reward': dict(before=None, after=5.0),
                    'capital_guardian_first_battle_clearance_pct': dict(before=None, after=80),
                }):
            raise ValueError('Capital clearance entry transfer requires the +5 first-battle reward at 80% clearance')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_clearance_reward.py'}
    elif kind == 'capital-guardian-approach-transfer':
        if (old_map.get('reward_profile') != 'capital_map_clearance'
                or not old_map.get('name', '').endswith('-default-capital-2')
                or old_map.get('capital_guardian_first_battle_clearance_pct') != 80
                or map_changes != {'capital_guardian_approach_rewards': dict(before=None, after=[.50, .75, 1.])}):
            raise ValueError('Guardian approach transfer requires only the three bonuses after 80% clearance')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_clearance_reward.py',
                   'stoix/envs/number_grid_guardian_route.py', 'stoix/envs/number_grid_capital_march.py',
                   'stoix/envs/number_grid_metrics.py'}
    elif kind == 'capital-guardian-armor-pickup-transfer':
        if (old_map.get('reward_profile') != 'capital_map_clearance'
                or not old_map.get('name', '').endswith('-default-capital-2')
                or map_changes != {'capital_guardian_armor_pickup_rewards':
                                   dict(before=None, after=dict(invulnerability=1.50, bark=.75))}):
            raise ValueError('Guardian armor pickup transfer requires only the two increased potion pickup bonuses')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_clearance_reward.py'}
    elif kind == 'capital-guardian-damage-transfer':
        if (game_map.get('campaign_objective') != 'capital_guardian'
                or not game_map.get('name', '').endswith('-default-capital')
                or set(map_changes) != {'capital_guardian_damage_milestone_reward', 'capital_guardian_no_retreat'}
                or game_map['capital_guardian_no_retreat'] is not True
                or not game_map['capital_guardian_damage_milestone_reward'] > 0):
            raise ValueError('Capital damage transfer requires the recorded damage reward and retreat restriction')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_training.py',
                   'stoix/envs/number_grid_episode_schema.py', 'stoix/envs/number_grid_episode_reports.py',
                   'numbergrid_episode_reports.py'}
    elif kind == 'capital-duke-potion-transfer':
        if (game_map.get('campaign_objective') != 'capital_guardian'
                or not game_map.get('name', '').endswith('-default-capital')
                or map_changes != {
                    'capital_guardian_highfather_use_reward': dict(
                        before=old_map.get('capital_guardian_highfather_use_reward'), after=3.0),
                    'capital_infernal_knight_reward': dict(
                        before=old_map.get('capital_infernal_knight_reward'), after=25.0)}):
            raise ValueError('Capital transfer requires the recorded Highfather acquisition and use rewards')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_training.py'}
    elif kind == 'capital-knight-entry-transfer':
        if (game_map.get('campaign_objective') != 'capital_guardian'
                or not game_map.get('name', '').endswith('-default-capital')
                or set(map_changes) != {'capital_guardian_auto_bark', 'capital_guardian_full_knight_entry_reward'}
                or game_map['capital_guardian_auto_bark'] is not True
                or not game_map['capital_guardian_full_knight_entry_reward'] > 0):
            raise ValueError('Capital transfer requires the recorded Knight entry reward and automatic bark potion')
        allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_capital_training.py',
                   'stoix/envs/number_grid_potions.py', 'stoix/envs/number_grid_metrics.py',
                   'stoix/envs/number_grid_episode_reports.py', 'numbergrid_episode_reports.py'}
    else:
        raise ValueError('Unknown warm-start transfer kind')
    if set(changed) - allowed:
        raise ValueError(f'Unrelated source changes in reward transfer: {changed}')
    if _source_changes(hashes, changed, root) != manifest.get('source_changes'):
        raise ValueError('Reward transfer source hashes differ from the reviewed manifest')
    return dict(manifest=str(Path(manifest_path).resolve()), **manifest)


def _guardian_potion_transfer(manifest_path, checkpoint_hash, old_map, game_map, hashes, changed, root):
    """Continuation across the reviewed Default Capital 2 potion mechanics."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('kind') != 'capital-guardian-potion-transfer' or manifest.get('checkpoint_sha256') != checkpoint_hash:
        raise ValueError('Guardian potion transfer manifest does not identify this checkpoint')
    if (old_map.get('reward_profile') != 'capital_boss_potential'
            or old_map.get('capital_guardian_auto_potions') is not None
            or game_map != {**old_map, 'capital_guardian_auto_potions': True}):
        raise ValueError('Guardian potion transfer must enable only automatic guardian potions')
    allowed = {'stoix/envs/number_grid.py', 'stoix/envs/number_grid_potions.py',
               'stoix/envs/number_grid_metrics.py', 'stoix/envs/number_grid_capital_boss_reward.py'}
    if set(changed) - allowed:
        raise ValueError(f'Unrelated source changes in guardian potion transfer: {changed}')
    if _source_changes(hashes, changed, root) != manifest.get('source_changes'):
        raise ValueError('Guardian potion transfer source hashes differ from the reviewed manifest')
    return dict(manifest=str(Path(manifest_path).resolve()), **manifest)


def prepare_warm_start(checkpoint, total, game_map, config, root, reward_transfer=None,
                       guardian_potion_transfer=None):
    """Validate a checkpoint and continue its LR schedule without restoring optimizer state."""
    path = Path(checkpoint).resolve()
    if path.name == 'params.msgpack' and (path.parent / 'results.json').exists():
        # Final weights of a finished run (user request 2026-10-17); results.json
        # records their steps and hash.
        parent = path.parent
        result = json.loads((parent / 'results.json').read_text())
        record = dict(training_steps=result['training_steps'], sha256=result['checkpoint_sha256'])
    else:
        parent = path.parent.parent
        records = json.loads((parent / 'checkpoints.json').read_text())
        record = next((r for r in records if (parent / r['path']).resolve() == path), None)
        if record is None:
            raise ValueError('Warm-start checkpoint is absent from its saved manifest')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record['sha256']:
        raise ValueError('Warm-start checkpoint hash mismatch')
    initial = record['training_steps']
    if not 0 < initial < total:
        raise ValueError('Total budget must exceed the checkpoint training steps')
    old_map = json.loads((parent / 'map.json').read_text())
    if reward_transfer is not None and guardian_potion_transfer is not None:
        raise ValueError('Specify a single warm-start migration')
    if old_map != game_map and reward_transfer is None and guardian_potion_transfer is None:
        raise ValueError('Warm-start map differs from the saved training map')
    hashes = json.loads((parent / 'source_hashes.json').read_text())
    # Diagnostics do not enter observations, rewards or optimizer updates.
    # Other environment, learner and configuration sources must still match.
    orchestration = {'benchmark_number_grid.py', 'numbergrid_tracking.py', 'numbergrid_warm_start.py',
                     'numbergrid_comet_dashboard.py', 'numbergrid_wandb_dashboard.py',
                     'numbergrid_episode_reports.py', 'stoix/envs/number_grid_episode_schema.py',
                     'stoix/envs/number_grid_episode_reports.py'}
    changed = [name for name, digest in hashes.items()
               if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
    transfer = None
    potion_transfer = None
    incompatible = [name for name in changed if name not in orchestration]
    if reward_transfer is not None:
        transfer = _reward_transfer(reward_transfer, record['sha256'], old_map, game_map,
                                    hashes, incompatible, root)
    elif guardian_potion_transfer is not None:
        potion_transfer = _guardian_potion_transfer(guardian_potion_transfer, record['sha256'], old_map,
                                                     game_map, hashes, incompatible, root)
    elif incompatible:
        raise ValueError(f'Warm-start source incompatibility: {changed}')
    previous = json.loads((parent / 'config.json').read_text())
    rate_names = ('actor_lr', 'critic_lr')
    parent_warm_start = previous.get('warm_start') or {}
    base_rates = parent_warm_start.get('base_learning_rates',
        {name: previous['system'][name] for name in rate_names})
    if {name: config['system'][name] for name in rate_names} != base_rates:
        raise ValueError('Warm-start base learning rates differ')
    # A child run stores decayed session rates in system. Compare the original
    # rates separately so another continuation still validates its configuration.
    system = {key: value for key, value in config['system'].items() if key not in rate_names}
    previous_system = {key: value for key, value in previous['system'].items() if key not in rate_names}
    if system != previous_system:
        raise ValueError('Warm-start system configuration differs')
    if config['network'] != previous['network']:
        raise ValueError('Warm-start network configuration differs')
    for name in ('num_envs', 'update_batch_size', 'num_updates_per_eval'):
        if config['arch'][name] != previous['arch'][name]:
            raise ValueError(f'Warm-start configuration differs: {name}')
    parent_initial = parent_warm_start.get('initial_training_steps', 0)
    decay = previous['system']['decay_learning_rates']
    fraction = (initial - parent_initial) / previous['arch']['total_timesteps']
    if fraction == 1:
        # A finished schedule has decayed to zero. Continue at the rate of one linear
        # schedule over the whole cumulative budget, decaying over the remainder.
        rates = {name: base_rates[name] * (1 - initial / total if decay else 1) for name in rate_names}
        schedule = 'Finished parent: cumulative linear-schedule rate, decay over remaining budget'
    elif 0 <= fraction < 1:
        rates = {name: previous['system'][name] * (1 - fraction if decay else 1) for name in rate_names}
        schedule = 'Continue from parent next-update rate, decay over remaining budget'
    else:
        raise ValueError('Warm-start steps exceed the parent schedule')
    return data, dict(
        checkpoint=str(path), parent_results=str(parent), checkpoint_sha256=record['sha256'],
        initial_training_steps=initial, target_training_steps=total,
        session_training_steps=total-initial, optimizer_restored=False,
        environment_state_restored=False, source_changes=changed, reward_transfer=transfer,
        guardian_potion_transfer=potion_transfer,
        base_learning_rates=base_rates, learning_rates=rates, learning_rate_schedule=schedule)
