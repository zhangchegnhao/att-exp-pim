"""Content audit includes ignored results, logs, archives and third-party sources."""
import hashlib
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot(root):
    files = {}
    for folder in root.iterdir():
        if folder.name in ('.git', '.venv', 'att_dram'):
            continue
        for p in folder.rglob('*') if folder.is_dir() else [folder]:
            if p.is_file() and not p.is_symlink():
                files[p.relative_to(root).as_posix()] = sha(p)
    return files


def digest(files):
    h = hashlib.sha256()
    for name in sorted(files, key=lambda x: x.encode()):
        h.update(f'{files[name]}  ./{name}\n'.encode())
    return h.hexdigest()


def compare(before, after):
    changed = [k for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)]
    return dict(before=digest(before), after=digest(after), changed=changed,
                files=len(before), results=sum(k.startswith('results/') for k in before),
                passed=not changed)
