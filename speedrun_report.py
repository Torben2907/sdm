"""Compare sample-quality speedruns logged by utils.SpeedrunCallback.

Usage:
  python speedrun_report.py ar=runs/ar/speedrun.jsonl \
    mdlm=runs/mdlm/speedrun.jsonl sdm=runs/sdm/speedrun.jsonl \
    --min-entropy 5.3 [--max-gen-ppl 60] [--plot speedrun.png]

A run reaches the target at the first evaluation with
gen_ppl <= max_gen_ppl and sample_entropy >= min_entropy. Without
--max-gen-ppl, the target defaults to the strictest Gen PPL that
every run reaches at the entropy floor.

Frontier mode (results of scripts/sweep_owt.py):
  python speedrun_report.py --frontier outputs/sweeps/*.jsonl \
    [--plot frontier.png]

Per training-time budget, prints the compute each model received and
the cuts through its Gen PPL / entropy Pareto frontier used by
Deschenaux et al. (2026), App. M: the lowest Gen PPL at entropy >= tau
("vertical cuts") and the highest entropy at Gen PPL <= tau
("horizontal cuts"), with the setting that achieves it. When a setting
was scored more than once, the rows with the most samples win and
their seeds are averaged. When a model was re-scored with more samples
(sweep_owt.py --grid frontier), only those points enter the cuts and
the frontier line: a screening point that wins a cut by noise would
bias the comparison. --include-screen uses every point.
"""

import argparse
import collections
import json
import math

# Real OWT validation data under the same metrics (the paper, App. M).
OWT_ENTROPY = 5.46
OWT_GEN_PPL = 15.2
ENTROPY_CUTS = (5.20, 5.35, 5.46, 5.65, 5.85)
GEN_PPL_CUTS = (12.5, 14.0, 15.2, 17.5, 20.0)
# Fixed categorical colors (reference palette slots 1-4, in order):
# a model keeps its color in every panel and every report.
MODEL_COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600')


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


# ---------------------------------------------------------------------
# Frontier mode
# ---------------------------------------------------------------------

def setting_key(setting):
  return json.dumps(setting, sort_keys=True)


def load_sweep_points(paths):
  """One point per (name, budget, setting): the rows with the most
  samples, averaged over their seeds."""
  groups = collections.defaultdict(list)
  for path in paths:
    with open(path) as f:
      for line in f:
        row = json.loads(line)
        groups[(row['name'], row.get('budget_h'),
                setting_key(row['setting']))].append(row)
  points = []
  for rows in groups.values():
    most = max(r['num_samples'] for r in rows)
    rows = [r for r in rows if r['num_samples'] == most]
    point = dict(rows[0])
    point['gen_ppl'] = sum(r['gen_ppl'] for r in rows) / len(rows)
    point['entropy'] = sum(r['entropy'] for r in rows) / len(rows)
    point['num_seeds'] = len(rows)
    points.append(point)
  return points


def pareto_front(points):
  """Points not dominated in (entropy higher, gen PPL lower), sorted
  by increasing entropy."""
  front = []
  for p in sorted(points, key=lambda r: (-r['entropy'], r['gen_ppl'])):
    if not front or p['gen_ppl'] < front[-1]['gen_ppl']:
      front.append(p)
  return front[::-1]


def describe(setting):
  """The paper's (p, T_start, lambda, gamma), plus T_finish and the
  SDM sampler steps and time grid."""
  t_start = (f'{setting["t_start"]:.2f}' if setting['anneal']
             else 'const')
  text = (f'p={setting["top_p"]:.2f} T={setting["temperature"]:.2f} '
          f'Ts={t_start} lam={setting["lam"]:g} '
          f'gam={setting["gamma"]:g}')
  if setting.get('steps') is not None:
    text += f' steps={setting["steps"]}'
  if setting.get('grid') is not None:
    text += f' grid={setting["grid"]}'
  return text


def budget_label(budget):
  return 'checkpoint' if budget is None else f'{budget:g} h'


def frontier_report(args):
  points = load_sweep_points(args.frontier)
  names = sorted({p['name'] for p in points})
  budgets = sorted({p.get('budget_h') for p in points},
                   key=lambda b: (b is None, b or 0))
  by = collections.defaultdict(list)
  for p in points:
    by[(p.get('budget_h'), p['name'])].append(p)
  # `cut` holds the points that enter the cuts and frontier lines.
  cut = {}
  for key, pts in by.items():
    most = max(p['num_samples'] for p in pts)
    cut[key] = (pts if args.include_screen
                else [p for p in pts if p['num_samples'] == most])

  for budget in budgets:
    present = [n for n in names if by[(budget, n)]]
    print(f'\n## Budget: {budget_label(budget)} of training\n')
    print('| model | step | train time [h] | tokens [B] | settings '
          '| samples/setting | in cuts |')
    print('|---|---|---|---|---|---|---|')
    for name in present:
      p = by[(budget, name)][0]
      hours = (f'{p["train_time_min"] / 60:.1f}'
               if p.get('train_time_min') is not None else '-')
      tokens = (f'{p["tokens"] / 1e9:.1f}' if p.get('tokens') else '-')
      samples = sorted({q['num_samples'] for q in by[(budget, name)]})
      print(f'| {name} | {p.get("step", "-")} | {hours} | {tokens} '
            f'| {len(by[(budget, name)])} '
            f'| {"/".join(map(str, samples))} '
            f'| {len(cut[(budget, name)])} |')

    print(f'\nLowest Gen PPL at entropy >= tau (real OWT: '
          f'{OWT_GEN_PPL} at {OWT_ENTROPY}):\n')
    print('| entropy >= | ' + ' | '.join(present) + ' |')
    print('|---|' + '---|' * len(present))
    for tau in args.entropy_cuts:
      cells = []
      for name in present:
        ok = [p for p in cut[(budget, name)] if p['entropy'] >= tau]
        best = min(ok, key=lambda p: p['gen_ppl']) if ok else None
        cells.append(f'{best["gen_ppl"]:.1f} ({describe(best["setting"])})'
                     if best else 'not reached')
      print(f'| {tau:.2f} | ' + ' | '.join(cells) + ' |')

    print('\nHighest entropy at Gen PPL <= tau:\n')
    print('| Gen PPL <= | ' + ' | '.join(present) + ' |')
    print('|---|' + '---|' * len(present))
    for tau in args.gen_ppl_cuts:
      cells = []
      for name in present:
        ok = [p for p in cut[(budget, name)] if p['gen_ppl'] <= tau]
        best = max(ok, key=lambda p: p['entropy']) if ok else None
        cells.append(f'{best["entropy"]:.2f} ({describe(best["setting"])})'
                     if best else 'not reached')
      print(f'| {tau:g} | ' + ' | '.join(cells) + ' |')

  if args.plot:
    plot_frontiers(args, names, budgets, by, cut)


def plot_frontiers(args, names, budgets, by, cut):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  colors = {n: MODEL_COLORS[i % len(MODEL_COLORS)]
            for i, n in enumerate(names)}
  if len(names) > len(MODEL_COLORS):
    print(f'[warn] more than {len(MODEL_COLORS)} models: colors '
          f'repeat; facet or drop models instead')
  ncols = min(len(budgets), 4)
  nrows = math.ceil(len(budgets) / ncols)
  fig, axes = plt.subplots(
    nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), sharex=True,
    sharey=True, squeeze=False, constrained_layout=True)
  hidden = 0
  for ax, budget in zip(axes.flat, budgets):
    for name in names:
      pts = by[(budget, name)]
      if not pts:
        continue
      hidden += sum(p['gen_ppl'] > args.max_plot_ppl for p in pts)
      ax.scatter([p['entropy'] for p in pts],
                 [p['gen_ppl'] for p in pts],
                 s=14, color=colors[name], alpha=0.25, linewidths=0)
      front = pareto_front(cut[(budget, name)])
      ax.plot([p['entropy'] for p in front],
              [p['gen_ppl'] for p in front], color=colors[name],
              lw=2, marker='o', ms=4, label=f'{name} (frontier)')
    ax.scatter([OWT_ENTROPY], [OWT_GEN_PPL], marker='*', s=160,
               color='#1f1f1f', zorder=5, label='real OWT data')
    ax.axvline(OWT_ENTROPY, color='#9c9c9c', lw=0.8, ls=':')
    ax.axhline(OWT_GEN_PPL, color='#9c9c9c', lw=0.8, ls=':')
    ax.set_title(f'{budget_label(budget)} of training', fontsize=11)
    ax.set_yscale('log')
    ax.set_ylim(top=args.max_plot_ppl)
    ax.grid(True, which='major', color='#e6e6e6', lw=0.6)
    ax.tick_params(colors='#5c5c5c', labelsize=9)
    for spine in ax.spines.values():
      spine.set_color('#c8c8c8')
  for ax in axes.flat[len(budgets):]:
    ax.set_visible(False)
  for ax in axes[-1]:
    ax.set_xlabel('unigram entropy [nats]  (higher = more diverse)')
  for ax in axes[:, 0]:
    ax.set_ylabel('Gen PPL, GPT-2 large  (lower = better)')
  handles, labels = axes.flat[0].get_legend_handles_labels()
  for ax in axes.flat[1:len(budgets)]:
    for h, l in zip(*ax.get_legend_handles_labels()):
      if l not in labels:
        handles.append(h)
        labels.append(l)
  fig.legend(handles, labels, loc='outside lower center',
             ncol=len(labels), frameon=False, fontsize=9)
  fig.suptitle('Gen PPL vs. entropy at matched training time '
               '(faint dots: all sampling settings)', fontsize=12)
  fig.savefig(args.plot, dpi=150)
  note = (f' ({hidden} points above Gen PPL {args.max_plot_ppl:g} '
          f'are off the plot)' if hidden else '')
  print(f'\nSaved plot to {args.plot}{note}')


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('runs', nargs='*', help='name=path.jsonl')
  parser.add_argument('--min-entropy', type=float, default=0.)
  parser.add_argument('--max-gen-ppl', type=float, default=None)
  parser.add_argument('--plot', default=None)
  parser.add_argument('--frontier', nargs='+', default=None,
                      help='sweep results (.jsonl) from '
                           'scripts/sweep_owt.py')
  parser.add_argument('--entropy-cuts', type=float, nargs='+',
                      default=list(ENTROPY_CUTS))
  parser.add_argument('--gen-ppl-cuts', type=float, nargs='+',
                      default=list(GEN_PPL_CUTS))
  parser.add_argument('--max-plot-ppl', type=float, default=300.)
  parser.add_argument('--include-screen', action='store_true',
                      help='frontier mode: let screening points enter '
                           'the cuts even when re-scored points exist')
  args = parser.parse_args()
  if args.frontier:
    frontier_report(args)
    return
  if not args.runs:
    parser.error('give name=path.jsonl runs, or --frontier')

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
