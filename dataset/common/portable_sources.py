"""Frozen, hash-bound rollout metadata carried inside a processed dataset."""
import hashlib
import json
from pathlib import Path

from .storage import resolve_raw, source_name, source_id, absolute_source

VERSION = 'papera-portable-dataset-v1'


def freeze(prepared, output):
    """Read sources only at build time; preserve original metadata bytes exactly."""
    episodes, roots, snapshots = [], set(), {}
    for ep in prepared['episodes']:
        matches = [f for f in ep['source_fingerprints']
                   if source_name(f['path']) == 'episode_metadata.json']
        if len(matches) != 1:
            raise ValueError(f'Exactly one frozen source metadata required: {ep["key"]}')
        record = matches[0]
        path = resolve_raw(record['path'])
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != record['sha256'] or len(content) != record['size']:
            raise ValueError(f'Source metadata changed: {path}')
        metadata = json.loads(content)
        binding = ep.get('source_task_binding', prepared['task_binding'])
        if metadata.get('task_binding') != binding or metadata.get('config', {}).get('task_binding') != binding:
            raise ValueError(f'Source task binding differs: {ep["key"]}')
        episodes.append({'key': ep['key'], 'original_path': record['path'],
                         'seed_source_path': path.resolve().as_posix(),
                         'sha256': record['sha256'], 'size': len(content),
                         'metadata_text': content.decode('utf-8')})
        roots.add(resolve_raw(ep['source_ref']['dataset_root']).resolve().parent)
        snapshots[str(path.resolve())] = record['sha256']
    # Include saved/rejected recordings, not just selected training episodes.
    seeds = []
    for path in sorted({p.resolve() for root in roots for p in root.rglob('episode_metadata.json')}):
        content = path.read_bytes()
        metadata = json.loads(content)
        if metadata.get('task_binding', {}).get('task_id') != prepared['task_id']:
            continue
        seed = metadata.get('seed')
        if type(seed) is not int or seed < 0:
            raise ValueError(f'Missing/invalid collection seed: {path}')
        sha = hashlib.sha256(content).hexdigest()
        if str(path) in snapshots and snapshots[str(path)] != sha:
            raise ValueError('Source metadata changed while freezing seed inventory')
        seeds.append({'path': path.as_posix(), 'sha256': sha, 'seed': seed,
                      'outcome': metadata.get('outcome')})
    _validate_seed_inventory(episodes, seeds)
    document = {'version': VERSION, 'task_id': prepared['task_id'], 'episodes': episodes,
                'seed_sources': seeds, 'seed_scope': 'saved records under frozen source task roots',
                'original_roots': sorted(p.as_posix() for p in roots)}
    from .training_pack import write_json
    write_json(Path(output) / 'sources.json', document)
    return document


def _validate_seed_inventory(episodes, seeds):
    """Bind selected records to the inventory, including repeated seed values."""
    if not isinstance(seeds, list) or not seeds:
        raise ValueError('Portable collection seed inventory missing or invalid')
    indexed = {}
    for record in seeds:
        if (not isinstance(record, dict) or type(record.get('seed')) is not int
                or record['seed'] < 0 or not isinstance(record.get('path'), str)
                or not absolute_source(record['path'])
                or not isinstance(record.get('sha256'), str)
                or len(record['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in record['sha256'])):
            raise ValueError('Portable collection seed inventory missing or invalid')
        identity = source_id(record['path'])
        if identity in indexed:
            raise ValueError('Portable collection seed inventory has duplicate source paths')
        indexed[identity] = record
    for episode in episodes:
        metadata = json.loads(episode['metadata_text'].encode('utf-8'))
        record = indexed.get(source_id(episode.get('seed_source_path', '')))
        if (type(metadata.get('seed')) is not int or metadata['seed'] < 0
                or record is None or record['sha256'] != episode['sha256']
                or record['seed'] != metadata['seed']
                or record.get('outcome') != metadata.get('outcome')):
            raise ValueError('Portable seed inventory omits or differs from a selected source')


def read(pack, manifest):
    """Never touch raw paths: all checks are against the local frozen package."""
    from .training_pack import within, verify_files
    if manifest.get('storage_contract') is None:
        return None
    if manifest['storage_contract'] != VERSION:
        raise ValueError('Unknown portable dataset storage contract')
    records = [r for r in manifest['files'] if r['path'] == 'sources.json']
    if len(records) != 1:
        raise ValueError('Portable dataset has no bound sources.json')
    verify_files(pack, records)  # Small metadata must always be hash checked.
    result = json.loads(within(pack, 'sources.json').read_text(encoding='utf-8'))
    if result.get('version') != VERSION or result.get('task_id') != manifest['task_id']:
        raise ValueError('Portable source identity mismatch')
    source_eps = result.get('episodes', [])
    indexed = {e['key']: e for e in source_eps}
    if len(indexed) != len(source_eps) or set(indexed) != {e['key'] for e in manifest['episodes']}:
        raise ValueError('Portable source episode set mismatch')
    for ep in manifest['episodes']:
        stored = indexed[ep['key']]
        matches = [r for r in ep['source_fingerprints']
                   if source_name(r['path']) == 'episode_metadata.json']
        raw = stored['metadata_text'].encode('utf-8')
        if (len(matches) != 1 or stored['sha256'] != matches[0]['sha256']
                or stored['original_path'] != matches[0]['path']
                or len(raw) != stored['size'] or len(raw) != matches[0]['size']
                or hashlib.sha256(raw).hexdigest() != stored['sha256']):
            raise ValueError('Portable metadata differs from frozen source fingerprint')
        metadata = json.loads(raw)
        binding = ep.get('source_task_binding', manifest['task_binding'])
        if metadata.get('task_binding') != binding or metadata.get('config', {}).get('task_binding') != binding:
            raise ValueError('Portable source provenance task binding mismatch')
    _validate_seed_inventory(source_eps, result.get('seed_sources', []))
    return result
