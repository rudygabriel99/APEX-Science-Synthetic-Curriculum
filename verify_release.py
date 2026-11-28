"""Check release hashes and optional byte-identical regeneration."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regenerated', type=Path)
    args = parser.parse_args()
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        member = ROOT / name
        if hashlib.sha256(member.read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Hash mismatch: {name}')
        print(f'OK {name}')
    if args.regenerated:
        original = ROOT / 'examples/apex_science/datasets/v4'
        for name in ('train.json', 'validation.json', 'evaluation.json', 'manifest.json'):
            if (original / name).read_bytes() != (args.regenerated / name).read_bytes():
                raise SystemExit(f'Regeneration mismatch: {name}')
            print(f'BYTE IDENTICAL {name}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
