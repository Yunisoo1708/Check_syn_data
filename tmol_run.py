"""Runs INSIDE the tmol environment (Python 3.12). Called by tmol_bridge.py, never by you.
Usage: <tmol python> tmol_run.py args.json result.json
Runs fast_relax_tmol from tmol_worker.py. That function saves the relaxed CIF itself and returns its path; this script writes the path to result.json."""
import json, sys
from tmol_worker import fast_relax_tmol

if __name__ == '__main__':
    args = json.load(open(sys.argv[1]))
    cif_path = fast_relax_tmol(**args)                       # your function: relaxes, saves the CIF, returns the path
    json.dump({'path': str(cif_path)}, open(sys.argv[2], 'w'))
