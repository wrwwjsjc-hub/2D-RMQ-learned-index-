from csv import DictReader
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / 'manifest.tsv').open(encoding='utf-8', newline='') as stream:
    for row in DictReader(stream, delimiter='\t'):
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root) or path.stat().st_size != int(row['bytes']):
            raise SystemExit(f"Invalid file path or length: {row['path']}")
        digest = sha256()
        with path.open('rb') as payload:
            for chunk in iter(lambda: payload.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != row['sha256']:
            raise SystemExit(f"SHA-256 mismatch: {row['path']}")
print('Artifact manifest verified. No experimental code was executed.')
