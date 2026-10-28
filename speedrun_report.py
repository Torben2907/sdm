"""Compare sample-quality speedruns logged by utils.SpeedrunCallback.

Usage:
  python speedrun_report.py ar=runs/ar/speedrun.jsonl \
    mdlm=runs/mdlm/speedrun.jsonl sdm=runs/sdm/speedrun.jsonl \
    --min-entropy 5.3 [--max-gen-ppl 60] [--plot speedrun.png]

A run reaches the target at the first evaluation with
gen_ppl <= max_gen_ppl and sample_entropy >= min_entropy. Without
--max-gen-ppl, the target defaults to the strictest Gen PPL that
every run reaches at the entropy floor.
"""

import argparse
import json


def load_run(path):
  records = {}
  with open(path) as f:
    for line in f:
      record = json.loads(line)
      # A requeued run may re-log a step; keep the latest.
      records[record['step']] = record
  return [records[k] for k in sorted(records)
          if records[k]['val/gen_ppl'] is not None]


def passes(record, max_gen_ppl, min_entropy):
  return (record['val/sample_entropy'] >= min_entropy
          and (max_gen_ppl is None
               or record['val/gen_ppl'] <= max_gen_ppl))


def best_gen_ppl(records, min_entropy):
  valid = [r['val/gen_ppl'] for r in records
           if passes(r, None, min_entropy)]
  return min(valid) if valid else float('inf')


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('runs', nargs='+', help='name=path.jsonl')
  parser.add_argument('--min-entropy', type=float, default=0.)
  parser.add_argument('--max-gen-ppl', type=float, default=None)
  parser.add_argument('--plot', default=None)
  args = parser.parse_args()

  runs = dict(run.split('=', 1) for run in args.runs)
  runs = {name: load_run(path) for name, path in runs.items()}
  target = args.max_gen_ppl
  if target is None:
    target = max(best_gen_ppl(r, args.min_entropy)
                 for r in runs.values())
    print(f'No --max-gen-ppl: using the strictest common target '
          f'{target:.2f}')
  print(f'Target: gen_ppl <= {target:.2f} at entropy >= '
        f'{args.min_entropy}\n')
  print(f'{"run":<12}{"time [min]":>12}{"step":>10}'
        f'{"tokens [B]":>12}{"best ppl":>10}')
  for name, records in runs.items():
    hit = next((r for r in records
                if passes(r, target, args.min_entropy)), None)
    best = best_gen_ppl(records, args.min_entropy)
    if hit is None:
      print(f'{name:<12}{"not reached":>12}{"-":>10}{"-":>12}'
            f'{best:>10.2f}')
    else:
      print(f'{name:<12}{hit["train_time_min"]:>12.1f}'
            f'{hit["step"]:>10}{hit["tokens"] / 1e9:>12.2f}'
            f'{best:>10.2f}')

  if args.plot:
    import matplotlib.pyplot as plt
    fig, (ax_ppl, ax_ent) = plt.subplots(
      1, 2, figsize=(11, 4), constrained_layout=True)
    for name, records in runs.items():
      times = [r['train_time_min'] for r in records]
      ax_ppl.plot(times, [r['val/gen_ppl'] for r in records],
                  marker='o', ms=3, label=name)
      ax_ent.plot(times, [r['val/sample_entropy'] for r in records],
                  marker='o', ms=3, label=name)
    ax_ppl.axhline(target, color='gray', ls='--', lw=1)
    ax_ppl.set_yscale('log')
    ax_ppl.set_xlabel('training time [min]')
    ax_ppl.set_ylabel('Gen PPL (GPT-2 large)')
    ax_ent.axhline(args.min_entropy, color='gray', ls='--', lw=1)
    ax_ent.set_xlabel('training time [min]')
    ax_ent.set_ylabel('unigram entropy [nats]')
    ax_ppl.legend()
    fig.savefig(args.plot, dpi=150)
    print(f'\nSaved plot to {args.plot}')


if __name__ == '__main__':
  main()
