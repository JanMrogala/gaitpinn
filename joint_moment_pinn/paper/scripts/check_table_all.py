"""Deterministic check: every number and every provenance tag in the rendered long table equals the checked cells.
Usage: python3 -I -B paper/scripts/check_table_all.py"""
import json, re, sys
from collections import Counter
P = '/path/to/pinn_feasibility'
d = json.load(open(f'{P}/reports/dataset_stats_all/rows.json'))
tex = open(f'{P}/paper/dataset_stats_all.tex').read()
body = tex.split('\\bottomrule\\endfoot', 1)[1].split('\\end{longtable}')[0]
rows = [r for r in re.split(r'\\\\\s*\n\\addlinespace(?:\[2pt\])?', body) if '&' in r]
def nums(t):
    t = t.replace('\\,', '').replace('\\allowbreak{}', '')
    return sorted(re.findall(r'\d+(?:\.\d+)?', t))
bad = 0
print('tex rows', len(rows), 'cell sets', len(d['cells']))
for r in rows:
    name = re.search(r'\\textbf\{([^}]*)\}', r).group(1).replace('\\&', '&')
    cand = [s for s, c in d['cells'].items() if c['dataset'].split(';')[0].replace('**', '').strip()[:25] == name[:25]]
    if len(cand) != 1:
        print('NO MATCH', name, cand); bad += 1; continue
    c = d['cells'][cand[0]]
    src = ' '.join(c[k] for k in ['dataset', 'participants', 'signals', 'conditions', 'amount', 'status'])
    a, b = Counter(nums(src)), Counter(nums(r))
    if a != b:
        print('NUM DIFF', cand[0], 'cells-only', sorted((a - b).elements()), 'tex-only', sorted((b - a).elements())); bad += 1
    nf, nr = len(re.findall(r'\[file', src)), len(re.findall(r'\[record', src))
    tf, tr = r.count('^{\\ast}'), r.count('^{\\dagger}')
    if (nf, nr) != (tf, tr):
        print('TAG DIFF', cand[0], 'cells file/record', (nf, nr), 'tex ast/dagger', (tf, tr)); bad += 1
print('mismatches:', bad)
sys.exit(1 if bad else 0)
