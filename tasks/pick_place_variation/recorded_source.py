"""Explicit rollout provenance for imported, untrimmed recorded-row episodes.

The historical export has layouts but no capture-time controller configuration
or seed inventory. Freeze the current registered reconstruction at import time;
never describe that reconstruction as recorded metadata or infer missing seeds.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

PACK_VERSION = 'papera-recorded-row-training-pack-v1'
SOURCE_VERSION = 'papera-recorded-row-sources-v1'
SCENE_PROVENANCE = 'reconstructed-not-capture-time-frozen'
CAMERA_MAPPING = {'overview': 'oblique'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _model_contract(config):
    from .scene import create_model

    model = create_model(config)
    fingers = [model.joint(f'left_finger_joint{i}').id for i in (1, 2)]
    actuator = model.actuator('left_actuator8').id
    maximum = float(model.jnt_range[fingers, 1].sum())
    if (not np.array_equal(model.jnt_range[fingers, 0], [0., 0.])
            or not np.array_equal(model.actuator_ctrlrange[actuator], [0., 255.])
            or not np.isclose(maximum, .1, rtol=0, atol=1e-12)
            or not np.isclose(2 * model.actuator_gainprm[actuator, 0] * 255
                              / -model.actuator_biasprm[actuator, 1], maximum)):
        raise ValueError('Recorded-row gripper conversion requires the 0.10 m Panda transmission')
    return {'gripper_max_width_m': maximum,
            'actual_fovy_degrees': float(model.vis.global_.fovy),
            'physics_timestep_s': float(model.opt.timestep)}


def freeze_runtime_scene():
    """Freeze a supported runtime reconstruction without reading the old project."""
    from tasks.registry import get
    from simulation.mujoco.dual_arm.config import config_hash
    from simulation.mujoco.common.training_camera import training_camera_metadata

    config = get('pick_place_variation').config()
    return {
        'provenance': SCENE_PROVENANCE,
        'config': config,
        'config_hash': config_hash(config),
        'runtime_camera': training_camera_metadata(config),
        **_model_contract(config),
        'capture_metadata_available': False,
        'capture_seed_inventory_complete': False,
        'execution_compatibility': {
            'runtime': 'registered-paperA-single-panda-plate-executor-v1',
            'runtime_control_hz': config['scene']['control_hz'],
            'recorded_action_hz': config['training_camera']['fps'],
            'action_width_conversion': 'recorded_0_255 * 0.10 / 255 metres',
            'state_width_conversion': 'none; measured finger sum already in metres',
            'capture_time_controller_equivalence': 'unknown',
            'historical_rollout_equivalence': False,
            'differences': [
                'The historical rollout applied one bounded pose update at 30 Hz; '
                'the registered Paper A executor applies updates at 60 Hz.',
                'The historical rollout thresholded the gripper at 127.5; '
                'the registered Paper A controller tracks continuous metric widths '
                'with its existing workspace and width-speed limits.',
            ],
        },
    }


def _validate_reconstruction(sources, manifest):
    from tasks.registry import validate_binding
    from simulation.mujoco.dual_arm.config import config_hash
    from simulation.mujoco.common.training_camera import training_camera_metadata

    runtime = sources.get('rollout_scene', {})
    if (runtime.get('provenance') != SCENE_PROVENANCE
            or runtime.get('capture_metadata_available') is not False
            or runtime.get('capture_seed_inventory_complete') is not False
            or sources.get('camera_mapping') != CAMERA_MAPPING
            or sources.get('known_capture_seeds') != []):
        raise ValueError('Imported rollout must preserve unknown capture metadata and seeds')
    config = runtime.get('config', {})
    task = validate_binding(manifest.get('task_binding'), 'pick_place_variation')
    if (config.get('task_binding') != manifest['task_binding']
            or config_hash(config) != runtime.get('config_hash')
            or config != task.config()):
        raise ValueError('Frozen reconstructed rollout settings differ from the registered task')
    if runtime.get('runtime_camera') != training_camera_metadata(config):
        raise ValueError('Frozen reconstructed rollout camera differs from the registered camera')
    physical = _model_contract(config)
    if any(runtime.get(key) != value for key, value in physical.items()):
        raise ValueError('Frozen reconstructed model FOV, timestep or gripper transmission differs')

    binding = sources.get('source_task_binding', {})
    if (binding.get('task_id') != 'pick_place_variation'
            or binding.get('version') != 'single-arm-recorded-row-v1'
            or binding.get('state_schema') != 'panda7_gripper_yaw_actual_finger_sum_m'
            or binding.get('action_schema') != 'base_hand_xyz_rpy_gripper_0_255'
            or binding.get('state_dim') != 9 or binding.get('action_dim') != 7
            or binding.get('camera') != 'overview' or binding.get('image_size') != [640, 480]
            or binding.get('nominal_action_hz') != 30):
        raise ValueError('Unsupported original recorded-row task contract')
    scene = binding.get('scene_config_content', {})
    camera = scene.get('camera', {})
    current_camera = config['training_camera']
    if (camera.get('name') != 'overview'
            or any(camera.get(key) != current_camera[key]
                   for key in ('lookat', 'distance', 'azimuth', 'elevation', 'width', 'height'))
            or camera.get('fovy') != physical['actual_fovy_degrees']
            or scene.get('physics_timestep_s') != physical['physics_timestep_s']
            or scene.get('action_hz') != current_camera['fps']
            or scene.get('initial_qpos') != config['scene']['home_qpos']
            or scene.get('randomization') != config['scene']['randomization']
            or scene.get('success') != config['scene']['pick_place']):
        raise ValueError('Original reconstructed scene/camera differs from the imported rollout scene')
    return copy.deepcopy(config), copy.deepcopy(runtime)


def load_scene_provenance(pack_dir, manifest=None, raw_root=None):
    """Return the normal rollout source contract using only the imported pack."""
    from dataset.pick_place_variation.recorded_pack import verify_contents
    from rollout.common.protocol import PROTOCOL_VERSION
    from simulation.mujoco.dual_arm.config import config_hash

    if raw_root is not None:
        raise ValueError('Imported datasets use pack/sources.json; raw_root cannot override provenance')
    root = Path(pack_dir).resolve()
    manifest_path = root / 'manifest.json'
    disk_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest is not None and manifest != disk_manifest:
        raise ValueError('Imported rollout manifest changed during loading')
    manifest = disk_manifest
    if manifest.get('version') != PACK_VERSION:
        raise ValueError('Expected an imported recorded-row training pack')
    verify_contents(root, manifest, check_hashes=False)
    sources_path = root / 'sources.json'
    raw_sources = sources_path.read_bytes()
    sources = json.loads(raw_sources)
    if sources.get('version') != SOURCE_VERSION:
        raise ValueError('Unsupported imported recorded-row source provenance')
    config, runtime = _validate_reconstruction(sources, manifest)
    episodes = sources.get('episodes', [])
    if (len(episodes) != len(manifest['episodes'])
            or len({row['key'] for row in episodes}) != len(episodes)
            or {row['key'] for row in episodes} != {row['key'] for row in manifest['episodes']}):
        raise ValueError('Imported source layouts do not match the pack episodes')

    entries, positions, yaws = [], [], []
    for row in sorted(episodes, key=lambda item: item['key']):
        initial = row['initial_state']
        layout = initial.get('layout', [])
        if (len(layout) != 4 or {item.get('name') for item in layout}
                != {'cube', 'distractor_blue', 'distractor_green', 'distractor_yellow'}):
            raise ValueError('Imported episode requires its complete recorded four-object layout')
        red = next(item for item in layout if item['name'] == 'cube')
        position = np.asarray([*red['xy_m'], red['z_m']], dtype=float)
        yaw = float(red['yaw_rad'])
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(yaw):
            raise ValueError('Imported episode has invalid recorded object pose')
        if ('seed' in initial and initial['seed'] is not None):
            raise ValueError('This recorded-row contract has no capture seed evidence')
        positions.append(position)
        yaws.append(yaw)
        entries.append({'episode': row['key'], 'path': f'sources.json#episodes/{row["key"]}',
                        'sha256': _digest(initial), 'seed': None,
                        'config_hash': runtime['config_hash'],
                        'config_provenance': SCENE_PROVENANCE,
                        'task_binding': copy.deepcopy(sources['source_task_binding']),
                        'initial_state': copy.deepcopy(initial),
                        'source_episode': copy.deepcopy(row['source_episode'])})

    xyz = np.asarray(positions)
    physical = {key: value for key, value in config.items() if key not in {'version', 'gesture_control'}}
    return {
        'version': PROTOCOL_VERSION, 'config': config, 'config_hash': config_hash(config),
        'physical_contract_sha256': _digest(physical),
        'pack_manifest_path': str(manifest_path),
        'pack_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'representative_source': copy.deepcopy(entries[-1]), 'sources': entries,
        'training_cameras': ['oblique'],
        'oblique_render_sources': {'recorded_overview': {
            'camera': runtime['runtime_camera'],
            'actual_fovy_degrees': runtime['actual_fovy_degrees'],
            'compatibility': {'mode': SCENE_PROVENANCE, 'camera_mapping': CAMERA_MAPPING,
                              'capture_time_render_identity_available': False},
        }},
        'raw_root': None, 'raw_seed_sources': [], 'metadata_source': 'pack/sources.json',
        'sources_sha256': hashlib.sha256(raw_sources).hexdigest(),
        'demonstration_seeds': [], 'capture_seed_inventory_complete': False,
        'observed_pose_ranges': {'object_position_min_m': xyz.min(0).tolist(),
                                 'object_position_max_m': xyz.max(0).tolist(),
                                 'object_yaw_min_rad': float(np.min(yaws)),
                                 'object_yaw_max_rad': float(np.max(yaws))},
        'quality_review': manifest.get('quality_review'),
        'source_task_bindings': [copy.deepcopy(sources['source_task_binding'])],
        'runtime_scene_source': SCENE_PROVENANCE,
        'execution_compatibility': runtime['execution_compatibility'],
        'scope': 'Exploratory evaluation of the registered scene reconstruction. '
                 'Capture-time physics/controller identity and collection seeds are unknown; '
                 'new evaluation seeds do not prove disjoint capture initial states or generalization.',
    }
