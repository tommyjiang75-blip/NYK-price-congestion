"""Record the software environment and hashes of the revision artifacts."""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/tensor_revision'


def main():
    cpu = next((line.split(':', 1)[1].strip()
                for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), 'unknown')
    paths = sorted(p for p in OUT.rglob('*') if p.is_file()
                   and p.suffix in {'.csv', '.json', '.npz'}
                   and p.name != 'manifest.json')
    paths += sorted(ROOT.glob('scripts/*tensor*.py'))
    paths += sorted(ROOT.glob('scripts/revision_*.py'))
    report = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu': cpu,
        'packages': {name: importlib.metadata.version(name)
                     for name in ['numpy', 'scipy', 'pandas', 'matplotlib', 'pyarrow']},
        'timing_protocol': 'Isolated processes; OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1',
        'files': {str(p.relative_to(ROOT)): {
            'bytes': p.stat().st_size,
            'sha256': hashlib.sha256(p.read_bytes()).hexdigest()
        } for p in sorted(set(paths))},
    }
    (OUT / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Recorded {len(report['files'])} files and the software environment")


if __name__ == '__main__':
    main()
