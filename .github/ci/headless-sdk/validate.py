"""Small CI receipt gates; no package installation or source modification."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess


def validate_source(expected, actual, telemetry):
    if not re.fullmatch(r'[0-9a-f]{40}', expected):
        raise ValueError('source_sha must be a full lowercase forty-hex commit')
    if actual != expected:
        raise ValueError('checkout HEAD differs from source_sha')
    if telemetry != '1':
        raise ValueError('ORT_DISABLE_TELEMETRY must be set before startup')


def provider_counts(events):
    counts = {}
    for event in events:
        if event.get('cat') != 'Node' or not event.get('name', '').endswith('_kernel_time'):
            continue
        provider = event.get('args', {}).get('provider')
        if provider:
            counts[provider] = counts.get(provider, 0) + 1
    if counts.get('CoreMLExecutionProvider', 0) == 0:
        raise ValueError('No profiled kernel was assigned to CoreML; registration is insufficient')
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('source', 'profile'))
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.mode == 'source':
        actual = subprocess.check_output(['git', '-C', str(args.path), 'rev-parse', 'HEAD'], text=True).strip()
        validate_source(os.environ.get('EXPECTED_SOURCE_SHA', ''), actual,
                        os.environ.get('ORT_DISABLE_TELEMETRY'))
        tree = subprocess.check_output(['git', '-C', str(args.path), 'rev-parse', 'HEAD^{tree}'], text=True).strip()
        print(json.dumps(dict(source_sha=actual, tree=tree, telemetry_opt_out=True)))
    else:
        files = sorted(args.path.glob('coreml-profile*.json'))
        if len(files) != 1:
            raise ValueError('Expected exactly one completed CoreML profiling report')
        counts = provider_counts(json.loads(files[0].read_bytes()))
        print(json.dumps(dict(gate='direct-coreml-assignment', passed=True,
                              kernel_provider_counts=counts, compute_units='CPUOnly',
                              scope='Direct Add witness; not factory node assignment or GPU/ANE evidence')))


if __name__ == '__main__':
    main()
