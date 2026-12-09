"""
Samples parameter sets for the software R&D deployment delay export.

Draws from the same joint distribution as mc_analysis.py and writes the samples,
with the seed, the ftm commit and a snapshot of the parameter workbook, so that
deployment_delay_run.mjs can run them through the JS model.

The workbook is read from the snapshot when one exists, so reruns use the same
parameters even if the Google Sheet changes. Delete the snapshot to refresh it.

Usage:
  python -m ftm.analysis.deployment_delay_sample -n 1600 --seed 2027
"""

import argparse
import json
import os
import shutil
import subprocess
import urllib.request

import numpy as np

from ..core.utils import get_option, set_option, get_export_url_from_gsheet, get_parameter_table, PROJECT_DIR
from ..stats.distributions import TakeoffParamsDist


def snapshot_workbook(out_dir):
  """ Downloads the workbook and the training requirements distribution once, and points the config at the copies """
  snapshot_dir = os.path.join(out_dir, 'sheet-snapshot')
  os.makedirs(snapshot_dir, exist_ok=True)

  sources = {
    'workbook.xlsx': get_export_url_from_gsheet(get_option('input_workbook')),
    'training-requirements.csv': csv_export_url(get_option('ajeya_dist_url')),
  }

  for filename, url in sources.items():
    path = os.path.join(snapshot_dir, filename)
    if not os.path.exists(path):
      with urllib.request.urlopen(url) as response, open(path, 'wb') as f:
        shutil.copyfileobj(response, f)

  set_option('input_workbook', os.path.join(snapshot_dir, 'workbook.xlsx'))
  set_option('ajeya_dist_url', os.path.join(snapshot_dir, 'training-requirements.csv'))

  return {filename: url for filename, url in sources.items()}


def csv_export_url(sheet_url):
  workbook_url, gid = sheet_url.split('#gid=')
  return get_export_url_from_gsheet(workbook_url, format='csv') + f'&gid={gid}'


def ftm_commit():
  return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_DIR, text=True).strip()


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('-n', '--n-samples', type=int, default=1600,
                      help='More than the export needs: the runner drops samples that fail the 2027 rule or throw')
  parser.add_argument('--seed', type=int, default=2027)
  parser.add_argument('--out-dir', default=os.path.join(PROJECT_DIR, '_output_', 'deployment_delay'))
  args = parser.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  sources = snapshot_workbook(args.out_dir)

  # scipy and the copula draw from NumPy's global generator
  np.random.seed(args.seed)

  parameter_table = get_parameter_table(tradeoff_enabled=True)
  parameter_table = parameter_table[['Conservative', 'Best guess', 'Aggressive', 'Type']]

  # Same settings as mc_analysis.py
  params_dist = TakeoffParamsDist(
    parameter_table=parameter_table,
    max_frac_automatable_tasks_goods=0,
    max_frac_automatable_tasks_rnd=0.05,
    resampling_method='all_but_training_requirements',
  )

  samples = params_dist.rvs(args.n_samples)

  output = {
    'seed': args.seed,
    'ftm_commit': ftm_commit(),
    'sheet_sources': sources,
    'settings': {
      'tradeoff_enabled': True,
      'max_frac_automatable_tasks_goods': 0,
      'max_frac_automatable_tasks_rnd': 0.05,
      'resampling_method': 'all_but_training_requirements',
    },
    'samples': [{k: float(v) for k, v in row.items()} for _, row in samples.iterrows()],
  }

  path = os.path.join(args.out_dir, 'samples.json')
  with open(path, 'w') as f:
    json.dump(output, f)

  print(f'Wrote {len(output["samples"])} samples to {path}')


if __name__ == '__main__':
  main()
