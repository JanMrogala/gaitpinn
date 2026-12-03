#!/usr/bin/env python3
"""make_transfer_list.py - the 60 inference passes of exp_transfer (exp_transfer/PRE_SPEC.md) as a
passes file for predict_transfer.py on LUMI (paths relative to the exp_pinn work dir).

C2D: Camargo A7 selected runs (sources/camargo_a7) -> Dimitrov data/dataset_final
D2C: Dimitrov selected runs (sources/dimitrov)     -> Camargo  data/dataset_a7
Arms A, A@B, B, D, G; seeds 0-2; treatments T1 (source standardisation) and T2 (target standardisation).
Output results_transfer/<direction>/<treatment>/<source run>/.

Usage: python3 -I -B make_transfer_list.py --out camargo_data/configs_transfer/passes.txt
"""
import argparse, os, sys

SOURCES = {
    'C2D': {'src_root': 'sources/camargo_a7', 'src_ds': 'data/dataset_a7', 'tgt_ds': 'data/dataset_final',
            'arms': {'A': 'A_h256_d4_lr1e-3', 'A@B': 'A_h512_d3_lr1e-3', 'B': 'B_h512_d3_lr1e-3',
                     'D': 'D_h256_d4_lr1e-3', 'G': 'G_c128_L4_lr1e-3'}},
    'D2C': {'src_root': 'sources/dimitrov', 'src_ds': 'data/dataset_final', 'tgt_ds': 'data/dataset_a7',
            'arms': {'A': 'A_h512_d3_lr3e-4', 'A@B': 'A_h512_d4_lr1e-3', 'B': 'B_h512_d4_lr1e-3',
                     'D': 'D_h512_d4_lr1e-3', 'G': 'G_c64_L3_lr3e-4'}},
}
SEEDS = (0, 1, 2)
TREATMENTS = ('T2', 'T1')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--results', default='results_transfer')
    a = ap.parse_args(argv)
    lines = ['# direction treatment source_run source_dataset target_dataset out   (exp_transfer/PRE_SPEC.md; 60 passes)']
    n = 0
    for direction, spec in SOURCES.items():
        for treatment in TREATMENTS:
            for arm, base in spec['arms'].items():
                for seed in SEEDS:
                    run = f'{base}_s{seed}'
                    lines.append(f'{direction} {treatment} {spec["src_root"]}/{run} {spec["src_ds"]} {spec["tgt_ds"]} '
                                 f'{a.results}/{direction}/{treatment}/{run}')
                    n += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'{n} passes -> {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
