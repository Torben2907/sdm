"""Sampling sweeps for the same-budget OWT comparison.

For each training-time budget, picks the last checkpoint of a speedrun
whose training time (validation excluded, utils.SpeedrunCallback) fits
in the budget. It then scores unconditional samples with
`main.py mode=sample_eval` over a grid of logit-shaping settings
(Deschenaux et al. 2026, App. M: temperature with power-law annealing,
sequence and local frequency penalties, top-p). Every setting is one
job on one GPU; jobs run in parallel, one per listed GPU. The script
can resume: a job whose result is already in --out is skipped.

Examples:
  # 1) Screen the grid with few samples (fast, noisy) at the largest
  #    budget only (budgets in hours of training time).
  python scripts/sweep_owt.py --algo sdm --name sdm \
    --run outputs/speedrun/sdm_floor --budgets 10.6 \
    --sampler-grid adaptive cosine \
    --grid screen --num-samples 32 --out outputs/sweeps/screen.jsonl

  # 2) Re-score the settings on each model's frontier with many
  #    samples and two seeds, at every budget; --settings-budget takes
  #    the settings from the screened budget. speedrun_report.py
  #    --frontier then prefers these rows over the screening ones.
  python scripts/sweep_owt.py --algo sdm --name sdm \
    --run outputs/speedrun/sdm_floor --budgets 2.7 5.3 7.9 10.6 \
    --grid frontier --from outputs/sweeps/screen.jsonl \
    --settings-budget 10.6 \
    --num-samples 256 --seeds 1 2 --out outputs/sweeps/final.jsonl

  # A checkpoint outside a speedrun (e.g. a released one):
  python scripts/sweep_owt.py --algo ar --name ar-released \
    --checkpoint /path/to/ar.ckpt --grid raw --out ...

Use --dry-run to list the jobs and --check to validate every job's
Hydra overrides without running anything.
"""

import argparse
import glob
import hashlib
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_BATCH_SIZE = 8

# The paper's temperature sweep (App. M), thinned for screening.
PAPER_TEMPERATURES = (0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75,
                      0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.18,
                      1.28)
SCREEN_TEMPERATURES = (0.30, 0.40, 0.50, 0.65, 0.80, 1.00)
PAPER_TOP_P = (0.92, 0.96)
PAPER_LAMBDAS = (1.5, 3.0, 4.5, 6.0, 8.0)
PAPER_GAMMAS = (2.0, 2.5)  # SDM only


# ---------------------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------------------

def load_speedrun(run_dir):
  records = {}
  with open(os.path.join(run_dir, 'speedrun.jsonl')) as f:
    for line in f:
      record = json.loads(line)
      records[record['step']] = record  # a requeue may re-log a step
  return [records[k] for k in sorted(records)]


def checkpoints_by_step(run_dir):
  ckpts = {}
  pattern = os.path.join(os.path.abspath(run_dir), 'checkpoints',
                         '*.ckpt')
  for path in glob.glob(pattern):
    match = re.fullmatch(r'\d+-(\d+)\.ckpt', os.path.basename(path))
    if match:
      ckpts[int(match.group(1))] = path
  return ckpts


def select_checkpoints(run_dir, budgets_h):
  """One entry per budget: the last evaluation within the budget and
  the checkpoint saved at that step (step numbers in speedrun.jsonl
  can be off by one after a requeue, hence the tolerance)."""
  records = load_speedrun(run_dir)
  ckpts = checkpoints_by_step(run_dir)
  selected = []
  for budget in budgets_h:
    fits = [r for r in records if r['train_time_min'] <= 60 * budget]
    if not fits:
      print(f'[skip] budget {budget} h: no evaluation within it')
      continue
    last_h = records[-1]['train_time_min'] / 60
    if len(fits) == len(records) and last_h < 0.95 * budget:
      print(f'[warn] budget {budget} h: the run has only reached '
            f'{last_h:.1f} h so far; using its latest checkpoint')
    record = fits[-1]
    steps = [s for s in ckpts if abs(s - record['step']) <= 1]
    if not steps:
      print(f'[skip] budget {budget} h: no checkpoint for step '
            f'{record["step"]}')
      continue
    if selected and selected[-1]['step'] == steps[0]:
      print(f'[skip] budget {budget} h: same checkpoint as the '
            f'{selected[-1]["budget_h"]} h budget')
      continue
    selected.append({
      'budget_h': budget,
      'checkpoint': ckpts[steps[0]],
      'step': steps[0],
      'train_time_min': record['train_time_min'],
      'tokens': record.get('tokens'),
    })
  return selected


# ---------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------

def setting(temperature=1.0, top_p=1.0, anneal=False, t_start=None,
            lam=0.0, gamma=0.0, steps=64, grid=None):
  return {'temperature': temperature, 'top_p': top_p,
          'anneal': anneal,
          't_start': (round(t_start, 4) if anneal else None),
          'lam': lam, 'gamma': gamma, 'steps': steps, 'grid': grid}


def build_grid(args):
  is_sdm = args.algo == 'sdm'
  steps_list = args.steps if is_sdm else [None]
  grid_types = args.sampler_grid if is_sdm else [None]
  temps = args.temperatures
  top_ps = args.top_p
  lams = args.lams
  # The local penalty exists for SDMs only.
  gammas = [0.0] + list(args.gammas) if is_sdm else [0.0]
  settings = []
  for steps, grid in itertools.product(steps_list, grid_types):
    common = {'steps': steps, 'grid': grid}
    if args.grid == 'raw':
      settings.append(setting(**common))
      continue
    # Stage A of the paper: temperature and top-p only.
    for temp, p in itertools.product(temps, top_ps):
      settings.append(setting(temperature=temp, top_p=p, **common))
    # Stages B-D: annealing, then the penalties.
    for temp, p, lam, gamma in itertools.product(
        temps, top_ps, [0.0] + list(lams), gammas):
      settings.append(setting(
        temperature=temp, top_p=p, anneal=True,
        t_start=args.anneal_ratio * temp, lam=lam, gamma=gamma,
        **common))
  return settings


def pareto_front(points):
  """Points not dominated in (entropy higher, gen PPL lower)."""
  front = []
  for p in sorted(points, key=lambda r: (-r['entropy'], r['gen_ppl'])):
    if not front or p['gen_ppl'] < front[-1]['gen_ppl']:
      front.append(p)
  return front


def thin(front, max_points):
  """At most `max_points` frontier points, evenly spaced in entropy
  (the extremes always kept)."""
  if len(front) <= max_points:
    return front
  lo, hi = front[-1]['entropy'], front[0]['entropy']
  picked = []
  for k in range(max_points):
    target = lo + (hi - lo) * k / (max_points - 1)
    best = min(front, key=lambda r: abs(r['entropy'] - target))
    if best not in picked:
      picked.append(best)
  return picked


def frontier_settings(path, name, budgets_h, entropy_window,
                      max_points):
  """Per budget, the settings on the (name, budget) Pareto frontier of
  earlier results, restricted to an entropy window and thinned."""
  rows = [json.loads(line) for line in open(path)]
  per_budget = {}
  for budget in budgets_h:
    pts = [r for r in rows if r['name'] == name
           and r.get('budget_h') == budget]
    front = [r for r in pareto_front(pts)
             if entropy_window[0] <= r['entropy'] <= entropy_window[1]]
    front = thin(front, max_points)
    print(f'  budget {budget} h: {len(front)} frontier settings '
          f'(of {len(pts)} scored)')
    per_budget[budget] = [r['setting'] for r in front]
  return per_budget


# ---------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------

def job_id(ckpt, s, num_samples, seed):
  key = json.dumps([os.path.abspath(ckpt), s, num_samples, seed],
                   sort_keys=True)
  return hashlib.sha1(key.encode()).hexdigest()[:12]


def overrides(algo, ckpt, s, num_samples, seed, job_dir):
  batches = -(-num_samples // EVAL_BATCH_SIZE)
  ov = [
    'mode=sample_eval', f'seed={seed}', f'algo={algo}',
    'data=openwebtext-split', 'model=small', 'model.length=1024',
    f'loader.batch_size={EVAL_BATCH_SIZE}',
    f'loader.eval_batch_size={EVAL_BATCH_SIZE}',
    'trainer.devices=1',
    f'sampling.num_sample_batches={batches}',
    f'sampling.p_nucleus={s["top_p"]}',
    f'algo.sampler.temperature={s["temperature"]}',
    f'sampling.anneal_temperature={s["anneal"]}',
    'sampling.temperature_start='
    + ('null' if s['t_start'] is None else str(s['t_start'])),
    f'sampling.freq_penalty={s["lam"]}',
    f'sampling.local_freq_penalty={s["gamma"]}',
    f'eval.checkpoint_path={ckpt}',
    f'eval.generated_samples_path={job_dir}/samples.json',
    f'hydra.run.dir={job_dir}',
    '+wandb.offline=true',
  ]
  if s['steps'] is not None:
    ov.append(f'sampling.steps={s["steps"]}')
  if s['grid'] is not None:
    ov.append(f'algo.sampler.grid={s["grid"]}')
  return ov


def check_overrides(jobs):
  """Compose every job's config in-process: catches unknown keys and
  invalid values before any GPU time is spent."""
  sys.path.insert(0, REPO)
  from hydra import compose, initialize_config_dir
  import main  # noqa: F401  (registers the OmegaConf resolvers)
  with initialize_config_dir(config_dir=os.path.join(REPO, 'configs'),
                             version_base=None):
    for job in jobs:
      ov = [o for o in job['overrides'] if not o.startswith('hydra.')]
      cfg = compose('config', overrides=ov)
      assert cfg.sampling.p_nucleus == job['setting']['top_p']
  print(f'All {len(jobs)} job configs compose.')


def run_job(job, gpu, out_path, lock):
  os.makedirs(job['dir'], exist_ok=True)
  cmd = [sys.executable, '-u', '-m', 'main'] + job['overrides']
  env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
             HYDRA_FULL_ERROR='1')
  start = time.time()
  with open(os.path.join(job['dir'], 'log.txt'), 'w') as log:
    proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log,
                          stderr=subprocess.STDOUT)
  samples = os.path.join(job['dir'], 'samples.json')
  if proc.returncode != 0 or not os.path.exists(samples):
    print(f'[fail] {job["id"]} on GPU {gpu}; see '
          f'{job["dir"]}/log.txt')
    return
  with open(samples) as f:
    scores = json.load(f)
  row = dict(job['meta'], id=job['id'], setting=job['setting'],
             num_samples=job['num_samples'], seed=job['seed'],
             gen_ppl=scores['generative_ppl'],
             entropy=scores['entropy'],
             sample_seconds=round(time.time() - start, 1))
  with lock:
    with open(out_path, 'a') as f:
      f.write(json.dumps(row) + '\n')
  print(f'[done] {job["id"]} budget={row.get("budget_h")} '
        f'gen_ppl={row["gen_ppl"]:.2f} entropy={row["entropy"]:.3f} '
        f'({row["sample_seconds"]:.0f} s)')


def main():
  parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--algo', required=True, choices=['ar', 'sdm'])
  parser.add_argument('--name', required=True,
                      help='model label in the results and the report')
  src = parser.add_mutually_exclusive_group(required=True)
  src.add_argument('--run', help='speedrun output dir')
  src.add_argument('--checkpoint', help='a single checkpoint')
  parser.add_argument('--budgets', type=float, nargs='+',
                      default=[6, 12, 24, 48],
                      help='training-time budgets in hours (--run)')
  parser.add_argument('--grid', default='screen',
                      choices=['raw', 'screen', 'paper', 'frontier'])
  parser.add_argument('--from', dest='from_path',
                      help='earlier results for --grid frontier')
  parser.add_argument('--settings-budget', type=float, default=None,
                      help='--grid frontier: take the frontier '
                           'settings found at this budget (as given '
                           'when screening) and run them at every '
                           'budget, so only one budget is screened')
  parser.add_argument('--entropy-window', type=float, nargs=2,
                      default=[4.9, 6.2],
                      help='--grid frontier: only frontier points with '
                           'entropy in this range (default brackets '
                           "the paper's cuts 5.20-5.85)")
  parser.add_argument('--max-frontier', type=int, default=12,
                      help='--grid frontier: at most this many '
                           'settings per budget')
  parser.add_argument('--temperatures', type=float, nargs='+',
                      default=None,
                      help='T_finish values (default: by --grid)')
  parser.add_argument('--top-p', type=float, nargs='+',
                      default=list(PAPER_TOP_P))
  parser.add_argument('--lams', type=float, nargs='+',
                      default=list(PAPER_LAMBDAS))
  parser.add_argument('--gammas', type=float, nargs='+',
                      default=list(PAPER_GAMMAS))
  parser.add_argument('--anneal-ratio', type=float, default=0.8,
                      help='T_start = ratio * T_finish (paper: 0.8)')
  parser.add_argument('--steps', type=int, nargs='+', default=[64],
                      help='SDM sampling steps (paper: 64)')
  parser.add_argument('--sampler-grid', nargs='+', default=['adaptive'],
                      help='SDM time grid(s): adaptive/linear/cosine')
  parser.add_argument('--num-samples', type=int, default=32)
  parser.add_argument('--seeds', type=int, nargs='+', default=[1])
  parser.add_argument('--gpus', default='0,1,2,3')
  parser.add_argument('--out', required=True, help='results .jsonl')
  parser.add_argument('--dry-run', action='store_true')
  parser.add_argument('--check', action='store_true')
  args = parser.parse_args()
  if args.temperatures is None:
    args.temperatures = list(PAPER_TEMPERATURES if args.grid == 'paper'
                             else SCREEN_TEMPERATURES)
  if args.num_samples % EVAL_BATCH_SIZE:
    parser.error(f'--num-samples must be a multiple of '
                 f'{EVAL_BATCH_SIZE}')

  if args.run:
    targets = select_checkpoints(args.run, args.budgets)
  else:
    targets = [{'budget_h': None,
                'checkpoint': os.path.abspath(args.checkpoint),
                'step': None, 'train_time_min': None, 'tokens': None}]
  if args.grid == 'frontier':
    if not args.from_path:
      parser.error('--grid frontier needs --from')
    budgets = [t['budget_h'] for t in targets]
    if args.settings_budget is None:
      front = frontier_settings(args.from_path, args.name, budgets,
                                args.entropy_window, args.max_frontier)
    else:
      # One screened budget supplies the settings for all of them.
      shared = frontier_settings(
        args.from_path, args.name, [args.settings_budget],
        args.entropy_window, args.max_frontier)[args.settings_budget]
      if not shared:
        parser.error(f'no frontier settings at budget '
                     f'{args.settings_budget:g} h in {args.from_path}')
      front = {b: shared for b in budgets}
  else:
    settings = build_grid(args)

  out_dir = os.path.splitext(os.path.abspath(args.out))[0] + '_jobs'
  done = set()
  if os.path.exists(args.out):
    done = {json.loads(line)['id'] for line in open(args.out)}
  jobs = []
  for target in targets:
    todo = (front[target['budget_h']] if args.grid == 'frontier'
            else settings)
    for s, seed in itertools.product(todo, args.seeds):
      jid = job_id(target['checkpoint'], s, args.num_samples, seed)
      if any(j['id'] == jid for j in jobs):
        continue
      job_dir = os.path.join(out_dir, jid)
      jobs.append({
        'id': jid, 'dir': job_dir, 'setting': s, 'seed': seed,
        'num_samples': args.num_samples,
        'meta': dict(target, name=args.name, algo=args.algo),
        'overrides': overrides(args.algo, target['checkpoint'], s,
                               args.num_samples, seed, job_dir),
      })
  pending = [j for j in jobs if j['id'] not in done]
  print(f'{len(jobs)} jobs over {len(targets)} checkpoint(s); '
        f'{len(jobs) - len(pending)} already done, '
        f'{len(pending)} to run.')
  for t in targets:
    print(f'  budget {t["budget_h"]} h -> {t["checkpoint"]}')

  if args.check:
    check_overrides(jobs)
  if args.dry_run or args.check:
    for job in pending[:3]:
      print(' '.join(['python -m main'] + job['overrides']))
    return

  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  work = queue.Queue()
  for job in pending:
    work.put(job)
  lock = threading.Lock()

  def worker(gpu):
    while True:
      try:
        job = work.get_nowait()
      except queue.Empty:
        return
      run_job(job, gpu, args.out, lock)

  threads = [threading.Thread(target=worker, args=(g.strip(),))
             for g in args.gpus.split(',')]
  for t in threads:
    t.start()
  for t in threads:
    t.join()


if __name__ == '__main__':
  main()
