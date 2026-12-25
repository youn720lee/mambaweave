"""Summarize MambaWeave Table 4 from <model>/<condition>/results.json files."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .corruption import CORRUPTIONS


def load_results(results_file):
    with open(results_file, encoding='utf-8') as f:
        return json.load(f)


def extract_sap(results):
    """Accept both LineEvaluator's sap10 and legacy sAP10 result keys."""
    for data in (results, results.get('metrics', {})):
        for key in ('sap10', 'sAP10', 'test_sap10'):
            if key in data:
                return float(data[key])
    raise KeyError(f'Cannot find sap10 in {list(results)}')


def mean_corrupted_sap10(scores):
    """Avg.C excludes the clean run and requires the complete five-corruption suite."""
    missing = [name for name in CORRUPTIONS if scores.get(name) is None]
    if missing:
        raise ValueError(f'Missing corruptions for Avg.C: {", ".join(missing)}')
    return mean(scores[name] for name in CORRUPTIONS)


def summarize_model(model_dir, severity=3):
    model_dir = Path(model_dir)
    scores = {'clean': extract_sap(load_results(model_dir / 'clean' / 'results.json'))}
    for name in CORRUPTIONS:
        path = model_dir / f'{name}_sev{severity}' / 'results.json'
        scores[name] = extract_sap(load_results(path))
    scores['avg_c'] = mean_corrupted_sap10(scores)
    scores['drop'] = scores['clean'] - scores['avg_c']
    return scores


def main(args):
    root = Path(args.results_dir)
    models = [root] if (root / 'clean').is_dir() else sorted(
        p for p in root.iterdir() if (p / 'clean').is_dir()
    )
    if not models:
        raise ValueError(f'No models found in {root}')

    # A partial average changes the benchmark. Fail with the missing path.
    table = {p.name: summarize_model(p, args.severity) for p in models}
    print(r'\begin{table}[t]')
    print(r'\centering')
    print(r'\caption{Structural AP at threshold 10 under five corruptions, severity '
          + str(args.severity) + '. Parentheses show changes from the clean score.}')
    print(r'\resizebox{\columnwidth}{!}{')
    print(r'\begin{tabular}{l|c|ccccc|c}')
    print(r'\toprule')
    print(r'Model & Clean & Gaussian & Motion & JPEG & Defocus & Snow & Avg.C \\')
    print(r'\midrule')
    for name, scores in table.items():
        clean = scores['clean']
        values = [name.replace('_', r'\_'), f'{clean:.1f}']
        for key in (*CORRUPTIONS, 'avg_c'):
            values.append(f'{scores[key]:.1f} ({scores[key] - clean:+.1f})')
        print(' & '.join(values) + r' \\')
    print(r'\bottomrule')
    print(r'\end{tabular}}')
    print(r'\end{table}')
    print()
    for name, scores in table.items():
        print(f"{name}  Clean {scores['clean']:.2f}  Avg.C {scores['avg_c']:.2f}  Drop {scores['drop']:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize robustness evaluation results')
    parser.add_argument('--results_dir', default='output/robustness')
    parser.add_argument('--severity', type=int, choices=range(1, 6), default=3)
    main(parser.parse_args())
