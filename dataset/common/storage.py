"""Project-relative data locations. Historical source names are provenance only."""
import json
from pathlib import Path, PureWindowsPath, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]


def locations(root=ROOT, *, engineering=False):
    root = Path(root).resolve()
    config = json.loads((ROOT / 'config/dataset_paths.json').read_text(encoding='utf-8'))
    base = root / '.local/checks/pipeline' if engineering else root
    result = {name: (base / value).resolve() for name, value in config.items()}
    if any(not path.is_relative_to(base) for path in result.values()):
        raise ValueError('Dataset directories must stay inside the project scope')
    return result


def source_id(value):
    """Compare frozen Windows/Linux source paths without resolving them locally."""
    return str(value).replace('\\', '/')


def absolute_source(value):
    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()


def source_name(value):
    return source_id(value).rsplit('/', 1)[-1]


def resolve_raw(value, root=ROOT):
    """Explicit, recorded migration aliases; never guess by basename."""
    path = Path(value)
    if path.exists():
        return path.resolve()
    mapping = Path(root) / '.local/dataset_path_aliases.json'
    if mapping.is_file():
        for item in json.loads(mapping.read_text(encoding='utf-8'))['moves']:
            old, current = source_id(item['old']).rstrip('/'), Path(item['new'])
            name = source_id(value)
            if name == old or name.startswith(old + '/'):
                relative = name[len(old):].lstrip('/')
                candidate = (current / relative).resolve()
                if not candidate.is_relative_to(current.resolve()):
                    raise ValueError('Migrated source escapes its recorded root')
                return candidate
    return path
