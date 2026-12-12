#!/usr/bin/env python3
"""Run the Round35 experiments with stage-level resume."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parents[1]
ROOT = PROJECT / 'result/round35_r7_v1'
sys.path[:0] = [str(REPO / 'src'), str(REPO)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['baseline', 'ablations', 'diagnostics', 'pairs', 'mine', 'evaluate', 'all'],
                        default='all')
    parser.add_argument('--workers', type=int, default=16, choices=range(1, 33))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    framework = PROJECT / 'CoAlpha'
    worktree = framework / '.local/public-factor-v2'
    if args.stage in ('pairs', 'mine', 'evaluate', 'all'):
        from core.round35_r7_v1.contract import FRAMEWORK_V2

        if not (worktree / 'src/coalpha/routing.py').is_file():
            raise SystemExit('Check out the pinned daily factor task into the local framework worktree')
        changes = subprocess.check_output(['git', '-C', str(worktree), 'diff', '--name-only', FRAMEWORK_V2, '--', 'src'],
                                          text=True)
        if changes:
            raise SystemExit('Daily factor code differs from its pinned public release')
    sys.path.insert(0, str((worktree if worktree.is_dir() else framework) / 'src'))
    from coalpha.state import lock
    from core.round35_r7_v1 import experts

    original = PROJECT / 'result/round34_r7_v1'
    with lock(ROOT / 'private/run.lock'):
        experts.inputs(original, ROOT)
        if args.stage in ('baseline', 'all') or not (ROOT / 'audit/e0_parity.json').is_file():
            experts.replay_baseline(original, ROOT, args.workers, args.resume)
        if args.stage in ('ablations', 'all'):
            experts.run_ablations(REPO, ROOT, args.workers, args.resume)
        if args.stage in ('diagnostics', 'all'):
            from core.round35_r7_v1 import diagnostics
            diagnostics.run(ROOT)
        if args.stage in ('pairs', 'mine', 'evaluate', 'all'):
            from core.round35_r7_v1 import study
            study.run(REPO, ROOT, framework, args)


if __name__ == '__main__':
    main()
