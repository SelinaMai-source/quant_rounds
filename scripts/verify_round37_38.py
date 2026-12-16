"""Read the archived inputs and validate every new native account before export."""
from pathlib import Path
import argparse
import sys
REPO=Path(__file__).resolve().parents[1]
PROJECT=REPO.parents[1]
sys.path[:0]=[str(REPO),str(REPO/"src"),str(PROJECT/"CoAlpha/.local/public-factor-v2/src")]

if __name__=='__main__':
    from core.round37_core_pool.results import collect
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=['round37_core_pool','round38_factor_v3','round38_factor_v3_extension'])
    collect(PROJECT/'result'/parser.parse_args().study,REPO)
