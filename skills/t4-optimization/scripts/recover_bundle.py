"""Recover a hash-pinned embedded source ZIP without executing Notebook code."""
import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

V23_HASH = '4221bfca113ec23d6edc3cd3e0cfbd27970063a80b67bcd5a6c833104ad0285c'


def recover(notebook, expected_hash=V23_HASH):
    for cell in reversed(notebook['cells']):
        if cell.get('cell_type') != 'code':
            continue
        try:
            tree = ast.parse(''.join(cell['source']))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            value = node.value
            # v23 uses source_b64="..."; v26/v27 use bundle=base64.b64decode("...").
            if 'source_b64' in targets:
                literal = value
            elif 'bundle' in targets and isinstance(value, ast.Call):
                fn = value.func
                if not (isinstance(fn, ast.Attribute) and fn.attr == 'b64decode' and isinstance(fn.value, ast.Name) and fn.value.id == 'base64' and len(value.args) == 1 and not value.keywords):
                    continue
                literal = value.args[0]
            else:
                continue
            if not isinstance(literal, ast.Constant) or not isinstance(literal.value, str):
                continue
            try:
                raw = base64.b64decode(literal.value, validate=True)
            except ValueError:
                continue
            if hashlib.sha256(raw).hexdigest() != expected_hash:
                continue
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                names = z.namelist()
                if len(set(names)) != len(names) or any(PurePosixPath(n).is_absolute() or '..' in PurePosixPath(n).parts or '\\' in n for n in names):
                    raise ValueError('unsafe ZIP names')
                manifest = json.loads(z.read('manifest.json'))
                if not isinstance(manifest, dict) or set(names) != set(manifest) | {'manifest.json'} or 'manifest.json' in manifest:
                    raise ValueError('ZIP manifest coverage mismatch')
                if z.testzip() is not None or any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in manifest.items()):
                    raise ValueError('ZIP integrity mismatch')
            return raw
    raise ValueError('no embedded bundle matching expected hash')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('notebook', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--sha256', default=V23_HASH)
    a = p.parse_args()
    raw = recover(json.loads(a.notebook.read_text(encoding='utf-8')), a.sha256)
    with a.output.open('xb') as f:
        f.write(raw)
    print('verified', len(raw), hashlib.sha256(raw).hexdigest())
