"""Import the historical contiguous S9/A7 records without inventing control ticks.

This is a separate data contract, not a Safe Stitch certificate. Only the
gripper command unit and the public camera name change. Original arrays,
layouts, videos and asynchronous hand logs remain available inside the pack.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

import numpy as np

from dataset.common.training_pack import file_record, sha256, verify_files, within, write_json
from dataset.splits import all_train

VERSION = 'papera-recorded-row-training-pack-v1'
SOURCE_VERSION = 'papera-single-arm-full-episode-pack-v1'
SEQUENCE_VERSION = 'raw-contiguous-episode-v1'
ALIGNMENT = 'recorded-row-commanded-fk-target-v1'
STORAGE_VERSION = 'papera-portable-dataset-v1'
SOURCES_VERSION = 'papera-recorded-row-sources-v1'
TASK = 'pick_place_variation'
CAMERA_MAPPING = {'overview': 'oblique'}
GRIPPER_MAX_WIDTH_M = .1
TIME_SEMANTICS = 'export_nominal_frame_index_div_30_not_physics_time'


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def _link_or_copy(source, destination, *, hardlink=True):
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f'Expected an ordinary source file: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def _metric_action(original):
    action = original.copy()
    action[:, 6] = original[:, 6] * GRIPPER_MAX_WIDTH_M / 255.
    return action


def _converted_arrays(original):
    arrays = dict(original, **{'raw/action': original['action'].copy()})
    arrays['action'] = _metric_action(original['action'])
    # The old two-hand slots contain no supervision. Preserve those placeholders
    # separately while exposing the actual single-arm model shape, still masked.
    for name in ('category_id', 'category_mask', 'task_geometry_mask', 'hand_normalized'):
        arrays['raw/legacy_pack/'+name] = original[name].copy()
        arrays[name] = original[name][:, :1].copy()
    arrays['raw/legacy_pack/control_epoch'] = original['control_epoch'].copy()
    arrays['control_epoch'] = np.full_like(original['control_epoch'], -1)
    return arrays


def _validate_original(arrays, n):
    required = {'state', 'action', 'action_mask', 'raw_frame_index', 'original_time_s',
                'training_frame_index', 'training_time_s', 'train_sequence_id',
                'sequence_frame_index', 'sequence_time_s', 'source_control_tick',
                'action_control_tick', 'action_time_s', 'category_id', 'category_mask',
                'task_geometry_mask', 'hand_normalized', 'control_epoch'}
    if required - arrays.keys():
        raise ValueError('Source lacks the recorded-row array contract')
    if (arrays['state'].shape != (n, 9) or arrays['action'].shape != (n, 7)
            or arrays['state'].dtype != np.float32 or arrays['action'].dtype != np.float32
            or not np.isfinite(arrays['state']).all() or not np.isfinite(arrays['action']).all()
            or not np.isin(arrays['action'][:, 6], [0., 255.]).all()
            or not arrays['action_mask'].all()
            or np.any(arrays['source_control_tick'] != -1) or np.any(arrays['action_control_tick'] != -1)
            or arrays['category_mask'].any() or arrays['task_geometry_mask'].any()):
        raise ValueError('Incompatible recorded state/action/tick/auxiliary semantics')
    for name in ('raw_frame_index', 'training_frame_index', 'sequence_frame_index'):
        if not np.array_equal(arrays[name], np.arange(n)):
            raise ValueError(f'Source episode has missing/reordered rows: {name}')
    for name in ('original_time_s', 'action_time_s', 'training_time_s', 'sequence_time_s'):
        if arrays[name].shape != (n,) or not np.allclose(arrays[name], np.arange(n)/30, rtol=0, atol=1e-4):
            raise ValueError(f'Source nominal clock differs: {name}')
    if not np.array_equal(arrays['train_sequence_id'], np.zeros(n, dtype=np.int64)):
        raise ValueError('Source is not one whole contiguous episode')
    if any(value.ndim == 0 or len(value) != n for value in arrays.values()):
        raise ValueError('Source array row counts differ')


def _sequence(n):
    return {'version': SEQUENCE_VERSION, 'action_alignment': ALIGNMENT, 'gaps': [],
            'sequences': [{'train_sequence_id': 0, 'frame_count': n,
                           'first_raw_frame_index': 0, 'last_raw_frame_index': n-1,
                           'first_training_frame_index': 0, 'last_training_frame_index': n-1}],
            'cropping_applied': False, 'safe_stitch_applied': False,
            'clock': TIME_SEMANTICS, 'control_tick_available': False}


def _diagnostics(n):
    return {'frames': n, 'gaps': [], 'frame_filter_applied': False,
            'recorded_action_valid_frames': n, 'physical_causality_verified': False,
            'gesture_valid_hands': 0, 'geometry_valid_hands': 0,
            'clock': TIME_SEMANTICS, 'virtual_sequence': _sequence(n),
            'auxiliary_training': 'unavailable; source labels retained without reinterpretation'}


def _rows(arrays, entry):
    for i in range(entry['frames']):
        yield {'raw_frame_index': i, 'original_time_s': float(arrays['original_time_s'][i]),
               'keep': True, 'session': entry['session'], 'source_episode': entry['episode_id'],
               'state_recorded': arrays['state'][i].tolist(),
               'action_recorded': arrays['action'][i].tolist(),
               'source_action_recorded': arrays['raw/action'][i].tolist(),
               'train_sequence_id': 0, 'training_frame_index': i, 'sequence_frame_index': i,
               'source_control_tick': -1, 'action_control_tick': -1,
               'control_epoch': None, 'physics_time_s': None,
               'action_alignment': ALIGNMENT, 'time_semantics': TIME_SEMANTICS}


def _source_manifest(root, expected_episodes=None, expected_frames=None):
    source = _json(root/'manifest.json')
    if (source.get('version') != SOURCE_VERSION or source.get('sequence_contract') != SEQUENCE_VERSION
            or source.get('action_alignment') != ALIGNMENT or source.get('complete') is not True
            or source.get('task_id') != TASK or source.get('engineering_only') is not False
            or source.get('cameras') != ['overview'] or source.get('state_dim') != 9
            or source.get('action_dim') != 7 or source.get('cropping_applied') is not False
            or source.get('config') != {'image_width': 640, 'image_height': 480, 'fps': 30}):
        raise ValueError('Expected the complete historical uncropped pick-place Pack')
    entries = source['episodes']
    expected_episodes = len(entries) if expected_episodes is None else expected_episodes
    expected_frames = source.get('total_frames') if expected_frames is None else expected_frames
    if (len(entries) != expected_episodes or source.get('total_frames') != expected_frames
            or not entries or any(type(e.get('frames')) is not int or e['frames'] <= 0 for e in entries)
            or sum(e['frames'] for e in entries) != expected_frames
            or len({e['key'] for e in entries}) != len(entries)
            or len({e['episode_id'] for e in entries}) != len(entries)):
        raise ValueError('Source episode/frame totals differ from the requested migration')
    return source


def _raw_numeric(raw):
    import pyarrow.parquet as pq
    groups = {}
    for path in sorted((raw/'data').rglob('*.parquet')):
        for row in pq.read_table(path).to_pylist():
            groups.setdefault(row['episode_index'], []).append(row)
    return {key: sorted(rows, key=lambda row: row['frame_index']) for key, rows in groups.items()}


def _match_raw(arrays, rows):
    if [r['frame_index'] for r in rows] != list(range(len(arrays['state']))):
        raise ValueError('Original parquet rows differ from Pack frame order')
    for name, field in [('state', 'observation.state'), ('action', 'action'),
                        ('original_time_s', 'timestamp'),
                        *[(name, name[4:]) for name in arrays if name.startswith('raw/observation.')]]:
        expected = np.asarray([row[field] for row in rows], dtype=arrays[name].dtype)
        if not np.array_equal(arrays[name], expected, equal_nan=True):
            raise ValueError(f'Original parquet/Pack values differ: {name}')


def build(source_pack, output, *, source_raw, hardlink=True, render_videos=False,
          expected_episodes=None, expected_frames=None, engineering=False):
    """Create a standalone all-train version; never alter the historical source.

    Expected counts optionally pin a specific migration. Engineering fixtures
    must explicitly pass engineering=True. Viewing videos reuse the complete episode
    videos; render_videos=True instead encodes the unchanged training RGB cache.
    """
    source_pack, source_raw, output = map(lambda p: Path(p).resolve(), (source_pack, source_raw, output))
    for source in (source_pack, source_raw):
        if source == output or source in output.parents or output in source.parents:
            raise ValueError('Output must be separate from both source directories')
    if output.exists():
        raise FileExistsError(f'Choose a new migration directory: {output}')
    source = _source_manifest(source_pack, expected_episodes, expected_frames)
    original_manifest_hash = sha256(source_pack/'manifest.json')
    positions = {row['episode_index']: row for row in
                 map(json.loads, (source_raw/'episode_videos/initial_positions.jsonl').read_text('utf-8').splitlines())}
    numeric = _raw_numeric(source_raw)
    if set(numeric) != {e['episode_id'] for e in source['episodes']}:
        raise ValueError('Raw parquet episode inventory differs from the source Pack')
    # Validate all small numeric/layout inputs before allocating output/cache files.
    for entry in source['episodes']:
        arrays = _arrays(within(source_pack, entry['arrays']))
        _validate_original(arrays, entry['frames'])
        _match_raw(arrays, numeric[entry['episode_id']])
        layout = _json(within(source_pack, entry['initial_layout']))
        if layout != positions[entry['episode_id']] or 'seed' in layout:
            raise ValueError('Original layout differs or unexpectedly claims a capture seed')
        if layout['source_dataset'] != entry['session_id'] or layout['frames'] != entry['frames']:
            raise ValueError('Original layout session/frame mapping differs')
        if not (source_raw/f"hand_trajectories/episode-{entry['episode_id']:06d}.jsonl").is_file():
            raise ValueError('Missing original asynchronous hand log')
    del numeric
    from tasks.registry import get
    from tasks.data_schema import descriptor
    from tasks.pick_place_variation.recorded_source import freeze_runtime_scene
    task = get(TASK)
    task_binding = task.binding()
    runtime = freeze_runtime_scene()
    if not np.isclose(runtime['gripper_max_width_m'], GRIPPER_MAX_WIDTH_M):
        raise ValueError('Current runtime gripper calibration differs from the import')
    output.mkdir(parents=True)
    build_info = {'version': VERSION, 'complete': False, 'source_manifest_sha256': original_manifest_hash,
                  'hardlink_requested': bool(hardlink), 'render_videos': bool(render_videos)}
    write_json(output/'build.json', build_info)
    source_files = []
    for path in sorted(source_raw.rglob('*')):
        if path.is_symlink():
            raise ValueError('Raw source contains a symbolic link')
        if path.is_file():
            target = output/'source_dataset'/path.relative_to(source_raw)
            _link_or_copy(path, target, hardlink=hardlink)
            source_files.append(file_record(target, output))
    _link_or_copy(source_pack/'manifest.json', output/'source_pack/manifest.json', hardlink=hardlink)
    source_files.append(file_record(output/'source_pack/manifest.json', output))
    from dataset.common.crop_video import render_rgb, verify_video
    results, frozen_episodes = [], []
    for old in source['episodes']:
        key, n = old['key'], old['frames']
        folder = within(output, Path('episodes')/key)
        folder.mkdir(parents=True)
        original = _arrays(within(source_pack, old['arrays']))
        arrays = _converted_arrays(original)
        arrays_path, rgb_path = folder/'arrays.npz', folder/'rgb_oblique.npy'
        np.savez_compressed(arrays_path, **arrays)
        _link_or_copy(within(source_pack, old['rgb']), rgb_path, hardlink=hardlink)
        for field, filename in (('arrays', 'arrays.npz'), ('initial_layout', 'initial_layout.json')):
            target = output/'source_pack/episodes'/key/filename
            _link_or_copy(within(source_pack, old[field]), target, hardlink=hardlink)
            source_files.append(file_record(target, output))
        layout = _json(within(source_pack, old['initial_layout']))
        frozen_episodes.append({'key': key, 'initial_state': layout, 'source_episode': copy.deepcopy(old),
                                'capture_seed': None, 'capture_seed_status': 'unknown'})
        raw_video = output/'source_dataset/episode_videos'/f"episode_{old['episode_id']:06d}"/'overview.mp4'
        video_path = folder/'videos/oblique.mp4'
        if render_videos:
            video_check = render_rgb(rgb_path, video_path, 30)
        else:
            video_check = verify_video(raw_video, n, 30, 640, 480)
            _link_or_copy(raw_video, video_path, hardlink=hardlink)
        source_video = {'path': raw_video.relative_to(output).as_posix(), 'camera': 'overview',
                        'fps': 30, 'start_s': 0., 'end_s': n/30, 'frames': n, 'width': 640, 'height': 480}
        entry = {'key': key, 'session': old['session_id'], 'episode_id': old['episode_id'], 'frames': n,
                 'review_mode': 'recorded_full_episode', 'review_status': 'source_success',
                 'human_reviewed': False, 'training_candidate': True,
                 'source_ref': {'dataset_root': 'source_dataset', 'episode_index': old['episode_id']},
                 'source_fingerprints': [file_record(raw_video, output)],
                 'source_video': source_video, 'arrays_path': arrays_path.relative_to(output).as_posix(),
                 'data_npz': arrays_path.relative_to(output).as_posix(),
                 'image_paths': {'oblique': rgb_path.relative_to(output).as_posix()},
                 'index_path': (folder/'frames.jsonl').relative_to(output).as_posix(),
                 'diagnostics_path': (folder/'diagnostics.json').relative_to(output).as_posix(),
                 'sequence_path': (folder/'sequence.json').relative_to(output).as_posix(),
                 'original_arrays_path': f'source_pack/episodes/{key}/arrays.npz',
                 'initial_state_path': f'source_pack/episodes/{key}/initial_layout.json',
                 'source_outcome': old['source_outcome'],
                 'processed_video': {'path': video_path.relative_to(output).as_posix(), **video_check,
                                     'origin': 'training_rgb_cache' if render_videos else 'original_complete_episode_video'},
                 'video_check': video_check}
        with (folder/'frames.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
            for row in _rows(arrays, entry):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        write_json(folder/'sequence.json', _sequence(n))
        write_json(folder/'diagnostics.json', _diagnostics(n))
        entry['files'] = [file_record(path, output) for path in
                          (arrays_path, rgb_path, folder/'frames.jsonl', folder/'sequence.json',
                           folder/'diagnostics.json', video_path, raw_video)]
        write_json(folder/'result.json', entry)
        results.append(entry)
        print(f'Imported {key}: {n} unchanged recorded rows', flush=True)
    if sha256(source_pack/'manifest.json') != original_manifest_hash:
        raise ValueError('Source manifest changed during import')
    sources = {'version': SOURCES_VERSION, 'source_task_binding': source['task_binding'],
               'source': source['source'], 'source_manifest': source, 'episodes': frozen_episodes,
               'rollout_scene': runtime, 'camera_mapping': CAMERA_MAPPING,
               'known_capture_seeds': [], 'capture_seed_inventory_complete': False,
               'source_dataset': {'root': 'source_dataset', 'file_count': sum(
                   r['path'].startswith('source_dataset/') for r in source_files),
                   'files': [r for r in source_files if r['path'].startswith('source_dataset/')]}}
    write_json(output/'sources.json', sources)
    split = all_train(results)
    write_json(output/'split.json', split)
    provenance = {'version': 'papera-recorded-row-import-provenance-v1', 'task_id': TASK,
                  'task_binding': task_binding, 'engineering_only': engineering,
                  'source_manifest_sha256': original_manifest_hash, 'legacy_split': source['split'],
                  'split_change': 'new all-train package; historical source unchanged',
                  'action_transform': {'coordinate': 6, 'from': 'gripper_0_255', 'to': 'total_width_m',
                                       'multiply': GRIPPER_MAX_WIDTH_M, 'divide': 255.,
                                       'original': 'raw/action'},
                  'camera_mapping': CAMERA_MAPPING}
    write_json(output/'prepared.manifest.json', provenance)
    manifest = {'version': VERSION, 'pipeline_stage': 'training_pack', 'complete': True,
                'task_id': TASK, 'task_binding': task_binding, 'engineering_only': engineering,
                'storage_contract': STORAGE_VERSION, 'sequence_contract': SEQUENCE_VERSION,
                'action_alignment': ALIGNMENT, 'data_ready': True, 'training_ready': not engineering,
                'training_interface': 'training.act.pack_data.SafeStitchDataset',
                'created_at': datetime.now(timezone.utc).isoformat(),
                'cameras': ['oblique'], 'state_dim': 9, 'action_dim': 7,
                'data_schema': descriptor(task_binding), 'hand_order': ['left'],
                'categories': ['ILoveYou', 'Open_Palm', 'Closed_Fist'], 'stages': ['unknown'],
                'auxiliary_training_available': False,
                'availability': {'capture_seed': False, 'physical_control_tick': False,
                                 'physics_time': False, 'control_epoch': False,
                                 'per_frame_actual_done': False, 'auxiliary_supervision': False},
                'config': {'image_width': 640, 'image_height': 480, 'fps': 30, 'cameras': ['oblique']},
                'binding': {'prepared_manifest_sha256': sha256(output/'prepared.manifest.json'),
                            'source_manifest_sha256': original_manifest_hash},
                'cropping_applied': False, 'frame_filter_applied': False, 'normalization_applied': False,
                'episode_count': len(results), 'frame_count': sum(e['frames'] for e in results),
                'episodes': results, 'split': split, 'split_origin': provenance,
                'frozen_sources': 'sources.json', 'camera_mapping': CAMERA_MAPPING,
                'time_semantics': TIME_SEMANTICS,
                'files': [*source_files, *[file_record(output/name, output) for name in
                          ('sources.json', 'split.json', 'prepared.manifest.json')]]}
    verify_contents(output, manifest, check_hashes=False)
    write_json(output/'manifest.json', manifest)
    write_json(output/'build.json', {**build_info, 'complete': True})
    return manifest


def read_episode(root, key, manifest, include_evidence=True):
    """Same result shape as the official reader; no reinterpretation of physics."""
    root = Path(root).resolve()
    matches = [entry for entry in manifest['episodes'] if entry['key'] == key]
    if len(matches) != 1:
        raise ValueError(f'Unknown/duplicate recorded episode: {key}')
    entry = matches[0]
    arrays = _arrays(within(root, entry['arrays_path']))
    image = np.load(within(root, entry['image_paths']['oblique']), mmap_mode='r', allow_pickle=False)
    try:
        if image.dtype != np.uint8 or image.shape != (entry['frames'], 480, 640, 3):
            raise ValueError('Recorded RGB shape/type differs')
        diagnostics = _json(within(root, entry['diagnostics_path']))
        rows = None
        if include_evidence:
            rows = [json.loads(line) for line in within(root, entry['index_path']).read_text('utf-8').splitlines()]
        return {'key': key, 'entry': entry, 'arrays': arrays, 'images': {'oblique': image},
                'diagnostics': diagnostics, 'rows': rows}
    except BaseException:
        image._mmap.close()
        raise


def verify_contents(root, manifest, check_hashes=True):
    """Verify internal source parity, not unavailable capture-time causality."""
    root = Path(root).resolve()
    if (manifest.get('version') != VERSION or manifest.get('complete') is not True
            or manifest.get('sequence_contract') != SEQUENCE_VERSION or manifest.get('action_alignment') != ALIGNMENT
            or manifest.get('storage_contract') != STORAGE_VERSION or manifest.get('task_id') != TASK
            or manifest.get('cameras') != ['oblique'] or manifest.get('state_dim') != 9
            or manifest.get('action_dim') != 7 or manifest.get('cropping_applied') is not False
            or manifest.get('auxiliary_training_available') is not False):
        raise ValueError('Incompatible recorded-row Pack contract')
    from tasks.data_schema import PICK, schema_for
    if schema_for(manifest) != PICK:
        raise ValueError('Recorded Pack must declare the single-Panda metric schema')
    records = manifest['files']
    paths = [r['path'] for r in records]
    if len(paths) != len(set(paths)) or not {'sources.json', 'split.json', 'prepared.manifest.json', 'source_pack/manifest.json'} <= set(paths):
        raise ValueError('Missing/duplicate frozen source fingerprints')
    verify_files(root, records, check_hashes=check_hashes)
    # Small frozen provenance is always hashed, including lightweight training reads.
    verify_files(root, [r for r in records if r['path'] in {
        'sources.json', 'split.json', 'prepared.manifest.json', 'source_pack/manifest.json'}])
    sources = _json(root/'sources.json')
    old_manifest = _source_manifest(root/'source_pack')
    provenance = _json(root/'prepared.manifest.json')
    if (sources.get('version') != SOURCES_VERSION or sources.get('source_manifest') != old_manifest
            or sources.get('source_task_binding') != old_manifest['task_binding']
            or sources.get('source') != old_manifest['source'] or sources.get('camera_mapping') != CAMERA_MAPPING
            or sources.get('known_capture_seeds') != [] or sources.get('capture_seed_inventory_complete') is not False
            or provenance['task_binding'] != manifest['task_binding']
            or provenance['legacy_split'] != old_manifest['split']
            or provenance['source_manifest_sha256'] != sha256(root/'source_pack/manifest.json')
            or manifest['binding']['prepared_manifest_sha256'] != sha256(root/'prepared.manifest.json')):
        raise ValueError('Frozen recorded source provenance changed')
    inventory = sources['source_dataset']
    raw_records = [r for r in records if r['path'].startswith('source_dataset/')]
    actual_raw = sorted(p.relative_to(root).as_posix() for p in (root/'source_dataset').rglob('*') if p.is_file())
    if (inventory.get('root') != 'source_dataset' or inventory.get('files') != raw_records
            or inventory.get('file_count') != len(raw_records)
            or actual_raw != sorted(r['path'] for r in raw_records)):
        raise ValueError('Frozen original dataset inventory differs')
    entries = manifest['episodes']
    keys = [e['key'] for e in entries]
    if len(keys) != len(set(keys)) or keys != [e['key'] for e in old_manifest['episodes']]:
        raise ValueError('Recorded episode inventory/order differs')
    if manifest['split'] != all_train(entries) or _json(root/'split.json') != manifest['split']:
        raise ValueError('New recorded Pack must preserve its frozen all-train membership')
    frozen = {entry['key']: entry for entry in sources['episodes']}
    if len(frozen) != len(sources['episodes']) or set(frozen) != set(keys):
        raise ValueError('Frozen episode provenance inventory differs')
    total = 0
    for entry, old in zip(entries, old_manifest['episodes'], strict=True):
        n, key = entry['frames'], entry['key']
        required = {entry[name] for name in ('arrays_path', 'index_path', 'diagnostics_path', 'sequence_path')}
        required.update((entry['image_paths']['oblique'], entry['processed_video']['path']))
        episode_paths = [r['path'] for r in entry['files']]
        if len(episode_paths) != len(set(episode_paths)) or not required <= set(episode_paths):
            raise ValueError('Recorded episode lacks frozen file fingerprints')
        if (entry['original_arrays_path'] not in paths or entry['initial_state_path'] not in paths
                or entry['source_video']['path'] not in paths or entry['frames'] != old['frames']
                or entry['session'] != old['session_id'] or entry['episode_id'] != old['episode_id']):
            raise ValueError('Episode/source identity differs')
        verify_files(root, entry['files'], check_hashes=check_hashes)
        original = _arrays(within(root, entry['original_arrays_path']))
        _validate_original(original, n)
        item = read_episode(root, key, manifest)
        try:
            arrays = item['arrays']
            expected_arrays = _converted_arrays(original)
            if set(arrays) != set(expected_arrays):
                raise ValueError('Original array fields were dropped or fabricated')
            for name, expected in expected_arrays.items():
                if arrays[name].dtype != expected.dtype or not np.array_equal(arrays[name], expected, equal_nan=True):
                    raise ValueError(f'Recorded array changed beyond the gripper unit conversion: {name}')
            if not np.array_equal(arrays['raw/action'], original['action']):
                raise ValueError('Original action labels were not preserved')
            if (item['rows'] != list(_rows(arrays, entry)) or item['diagnostics'] != _diagnostics(n)
                    or _json(within(root, entry['sequence_path'])) != _sequence(n)):
                raise ValueError('Recorded frame/sequence evidence differs')
            frozen_entry = frozen[key]
            if (frozen_entry['source_episode'] != old or frozen_entry.get('capture_seed') is not None
                    or frozen_entry.get('capture_seed_status') != 'unknown'
                    or frozen_entry['initial_state'] != _json(within(root, entry['initial_state_path']))):
                raise ValueError('Recorded initial state/source entry differs')
            video = entry['processed_video']
            if (video['frames'], video['fps'], video['width'], video['height']) != (n, 30, 640, 480):
                raise ValueError('Recorded viewing video metadata differs')
        finally:
            item['images']['oblique']._mmap.close()
        total += n
    if (total != manifest['frame_count'] or total != old_manifest['total_frames']
            or len(entries) != manifest['episode_count']):
        raise ValueError('Recorded Pack totals differ')
    return {'valid': True, 'episodes': len(entries), 'frames': total, 'gaps': 0,
            'original_files': len(raw_records), 'training_started': False,
            'training_interface': manifest['training_interface'], 'manifest': manifest}
