"""Plan or apply a verified raw-only move; immutable manifests are not rewritten."""
import argparse
import hashlib
import json
from pathlib import Path
from dataset.common.storage import ROOT, locations
from dataset.manage_dataset import write_navigation


def inventory(root):
    root = root.resolve()
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Migration requires native directories, not symbolic links')
        if path.is_file():
            sha = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024*1024), b''): sha.update(block)
            result[path.relative_to(root).as_posix()] = (path.stat().st_size, sha.hexdigest())
    return result


def migrate(root=ROOT, *, apply=False):
    root = Path(root).resolve()
    paths = locations(root)
    moves = []
    for task in sorted(paths['processed'].iterdir() if paths['processed'].is_dir() else []):
        if not task.is_dir(): continue
        for source in sorted(task.iterdir()):
            if not source.is_dir() or not (source/'meta/info.json').is_file(): continue
            old = source.resolve()
            target = (paths['raw']/task.name/source.name).resolve()
            if not old.is_relative_to(paths['processed']) or not target.is_relative_to(paths['raw']):
                raise ValueError('Migration target escapes the project data directories')
            if target.exists(): raise FileExistsError(target)
            moves.append({'old':old.as_posix(), 'new':target.as_posix()})
    if not apply: return {'applied':False, 'moves':moves}
    ledger = root/'.local/dataset_path_aliases.json'
    recorded = json.loads(ledger.read_text(encoding='utf-8')) if ledger.exists() else {'moves':[]}
    for move in moves:
        source, target = Path(move['old']), Path(move['new'])
        before = inventory(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Publish the alias before the atomic rename. If the process stops after
        # moving, old frozen paths still resolve; an existing old path wins.
        journal = dict(move, status='planned')
        recorded['moves'] = [item for item in recorded['moves'] if item['old'] != move['old']]
        recorded['moves'].append(journal)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        write_navigation(ledger, recorded)
        moved = False
        try:
            # Both checked paths stay inside the workspace roots above.
            source.rename(target)
            moved = True
            if inventory(target) != before: raise ValueError('Raw file contents changed during migration')
            journal['status'] = 'verified'
            write_navigation(ledger, recorded)
        except Exception:
            if moved:
                target.rename(source)
            journal['status'] = 'rolled_back'
            try:
                write_navigation(ledger, recorded)
            except OSError:
                pass  # The published alias remains safe: the original exists.
            raise
    return {'applied':True, 'moves':moves}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true',help='Apply the verified raw directory moves')
    args=parser.parse_args()
    print(json.dumps(migrate(apply=args.apply),ensure_ascii=False,indent=2))
