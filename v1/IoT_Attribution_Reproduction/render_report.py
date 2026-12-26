"""Recreate the paper figures/tables without modifying the completed checkpoint."""
import argparse, shutil
from pathlib import Path
from src.report import build
FILES=('paired_summary.csv','risk_coverage.csv','sign_identity.csv','reference_bounds.csv',
       'joint_trials.csv','performance.csv','paired_files.csv','paired_plan_counts.csv')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    src=a.source.resolve();out=a.destination.resolve()
    if out.exists() or out.is_relative_to(src):raise ValueError('Choose a new output directory outside the source')
    for name in FILES:
        if not (src/name).is_file():raise FileNotFoundError(src/name)
    out.mkdir(parents=True)
    for name in FILES:shutil.copy2(src/name,out/name)
    build(out)
if __name__=='__main__':main()
