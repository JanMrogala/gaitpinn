"""Build the all-datasets statistics table (paper/dataset_stats_all.tex) from the verified rows of the
dataset-statistics workflow (wf_9c6c8838-d35) and the computed statistics of the three analysed sets
(paper/dataset_stats.json). Run from the project dir:
  python3 -I -B paper/scripts/dataset_table_all.py --journal <journal.jsonl>
Rows are taken from the refuter's corrected_row where a refuter ran, else from the extractor's row.
Markers: * computed from data files (own scripts); dagger = only from the project screening records;
unmarked = publication, README or repository page."""
import argparse, json, re, sys, datetime, os

P = '/path/to/pinn_feasibility'
ORDER = ['analysed', 'backup', 'fallback', 'reserve', 'later entry', 'screened', 'not qualifying', 'rejected', 'not usable']
ANALYSED = ['cmx7', 'camargo2021', 'dimitrov2023']
# Text replacements applied to the checked cells, each with its reason:
# cmx7 amount: the checker tagged "57 with segmented movements" [record] because its source was paper/dataset_stats.json;
#   that file is computed from the data files by paper/scripts/dataset_stats.py (runs_with_segments = 57), so the tag is [file].
CELL_FIXES = {'cmx7': {'amount': ('57 with segmented movements [record]', '57 with segmented movements [file]')}}


def read_journal(path):
    labels, results = {}, {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        if 'key' in e and 'label' in e:
            labels[e['key']] = e['label']
        if 'key' in e and 'result' in e:
            results[labels.get(e['key'], e['key'])] = e['result']
    return results


def tex(s):
    if s is None:
        return 'not verified'
    s = str(s)
    s = s.replace('\\', '\\textbackslash{}')
    for a, b in [('&', '\\&'), ('%', '\\%'), ('#', '\\#'), ('_', '\\_'), ('{', '\\{'), ('}', '\\}')]:
        s = s.replace(a, b)
    s = s.replace('\\textbackslash\\{\\}', '\\textbackslash{}')
    s = s.replace('~', '$\\approx$').replace('^', '\\^{}')
    s = s.replace('+-', '$\\pm$').replace('±', '$\\pm$').replace('°', '$^{\\circ}$').replace('–', '--').replace('—', '--')
    s = s.replace('≥', '$\\geq$').replace('≤', '$\\leq$').replace('×', '$\\times$').replace('µ', '$\\mu$').replace('μ', '$\\mu$')
    s = s.replace('**', '')
    s = re.sub(r'\s*\[file(?::[^\]]*)?\]', '$^{\\\\ast}$', s)
    s = re.sub(r'\s*\[record(?::[^\]]*)?\]', '$^{\\\\dagger}$', s)
    s = re.sub(r'\s*\[doc(?::[^\]]*)?\]', '', s)
    def grp(m):
        t = m.group(0)
        out = ''
        while len(t) > 3:
            out = '\\,' + t[-3:] + out
            t = t[:-3]
        return t + out
    ident = ''.join(f'(?<!{w})' for w in ['figshare ', 'Figshare ', 'Zenodo ', 'zenodo ', 'record ', 'records/', 'articles/', 'collections/', '1853/', 'arXiv:', 'arXiv ', 'ds', 'DataPort ', 'Mendeley ', 'ID ', 'id '])
    s = re.sub(r'(?<![\w,.\-])' + ident + r'\d{5,}(?![\w,.])', grp, s)   # thin-space grouping of 5+ digit integers, not identifiers
    def brk(m):
        t = m.group(0)
        if '$' in t or re.search(r'\\(?!_)', t):   # leave math and other macros alone
            return t
        return re.sub(r'(/|\.|-|\\_)', lambda k: k.group(0) + '\\allowbreak{}', t)
    s = re.sub(r'\S{16,}', brk, s)   # let long DOIs/URLs/paths break after / . - _
    return s


def fmt_int(n):
    s = f'{int(round(n)):d}'
    if len(s) <= 4:
        return s
    out = ''
    while len(s) > 3:
        out = '\\,' + s[-3:] + out
        s = s[:-3]
    return s + out


def override_analysed(slug, row, st):
    """Replace documentation values by the computed statistics of the three analysed sets."""
    c, g, d = st['cmx7'], st['camargo'], st['dimitrov']
    if slug == 'cmx7':
        row['n_participants_text'] = f'30 (11 with usable dynamometer traces) [file]; {c["sex"]["F"]} women / {c["sex"]["M"]} men [file]; age {c["age"]["mean"]:.1f} +- {c["age"]["sd"]:.1f} y, n = {c["age"]["n"]} recorded [file]'
        row['amount'] = (f'{c["runs_biodex_physio"]} dynamometer runs ({c["runs_with_segments"]} with segmented movements), {c["runs_eeg"]} EEG runs, {c["runs_nirs"]} fNIRS runs [file]; '
                         f'{c["strokes"]} strokes, {c["strokes_total_s"] / 60:.0f} min of movement [file]')
    elif slug == 'camargo2021':
        row['n_participants_text'] = (f'{g["n_subjects"]} [file]; body mass {g["mass_kg"]["min"]:.1f}--{g["mass_kg"]["max"]:.1f} kg, height {g["height_m"]["min"]:.2f}--{g["height_m"]["max"]:.2f} m [file]; '
                                      + '; '.join(x for x in [row.get('sex', ''), row.get('age', '')] if x and x != 'not stated'))
        row['amount'] = (f'{fmt_int(g["n_trials"])} trials, {fmt_int(g["n_frames"])} frames at 200 Hz = {g["hours_recorded"]:.1f} h, {fmt_int(g["n_usable"])} usable ({100 * g["usable_fraction"]:.1f} %) [file]')
    elif slug == 'dimitrov2023':
        row['n_participants_text'] = (f'{d["n_subjects"]} [file]; body mass {d["mass_kg"]["min"]:.1f}--{d["mass_kg"]["max"]:.1f} kg [file], height {d["height_measured_m"]["min"]:.2f}--{d["height_measured_m"]["max"]:.2f} m [file] (analysis input: proxy {d["height_proxy_m"]["min"]:.2f}--{d["height_proxy_m"]["max"]:.2f} m); '
                                      + '; '.join(x for x in [row.get('sex', ''), row.get('age', '')] if x and x != 'not stated'))
        row['amount'] = (f'{d["n_trials"]} trials kept, {fmt_int(d["n_frames"])} frames at 100 Hz = {d["hours_recorded"] * 60:.0f} min, {fmt_int(d["n_usable"])} usable ({100 * d["usable_fraction"]:.1f} %) [file]')
    return row


def participants_text(row):
    if 'n_participants_text' in row:
        return row['n_participants_text']
    n = row.get('n_participants')
    parts = [f'{n}' if n is not None else 'n not verified']
    if row.get('n_participants_note') and len(row['n_participants_note']) < 90:
        parts[0] += f' ({row["n_participants_note"]})'
    for k in ['sex', 'age']:
        v = row.get(k)
        if v and v.lower() not in ('not stated', 'not verified', 'unknown', 'none'):
            parts.append(v)
    return '; '.join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--journal', required=True, help='journal.jsonl of the extract/refute workflow (wf_9c6c8838-d35)')
    ap.add_argument('--cells-journal', default=None, help='journal.jsonl of the condense/check workflow (wf_2d4ba822-2c1); without it the raw fields are typeset')
    ap.add_argument('--stats', default=f'{P}/paper/dataset_stats.json')
    ap.add_argument('--out-tex', default=f'{P}/paper/dataset_stats_all.tex')
    ap.add_argument('--out-json', default=f'{P}/reports/dataset_stats_all/rows.json')
    a = ap.parse_args()
    res = read_journal(a.journal)
    st = json.load(open(a.stats))
    slugs = sorted({k.split(':', 1)[1] for k in res if k.startswith('extract:')})
    rows, verdicts = {}, {}
    for s in slugs:
        ex = res.get(f'extract:{s}')
        v = res.get(f'refute:{s}')
        row = (v or {}).get('corrected_row') or ex
        if not row:
            continue
        row = dict(row)
        row['_verified'] = bool(v)
        if v:
            verdicts[s] = {k: v.get(k) for k in ['checked', 'wrong', 'unverifiable', 'wording_issues']}
        if s in ANALYSED:
            row['status'] = 'analysed'
            row = override_analysed(s, row, st)
        rows[s] = row
    cells = {}
    if a.cells_journal:
        cres = read_journal(a.cells_journal)
        for s in rows:
            co = cres.get(f'condense:{s}')
            ch = cres.get(f'check:{s}')
            c = (ch or {}).get('corrected') or co
            if c:
                c = dict(c)
                c['_checked'] = bool(ch)
                c['_problems'] = (ch or {}).get('problems', [])
                for k, (old_t, new_t) in CELL_FIXES.get(s, {}).items():   # documented post-check fixes, see CELL_FIXES
                    assert old_t in c[k], (s, k, old_t)
                    c[k] = c[k].replace(old_t, new_t)
                    c.setdefault('_fixes', []).append(f'{k}: {old_t!r} -> {new_t!r}')
                cells[s] = c
        # deterministic check: every number in a cell must occur in the verified row
        for s, c in cells.items():
            hay = json.dumps(rows[s], ensure_ascii=False)
            hay_n = set(re.findall(r'\d+(?:\.\d+)?', hay))
            for k in ['dataset', 'participants', 'signals', 'conditions', 'amount', 'status']:
                for tok in re.findall(r'\d+(?:\.\d+)?', re.sub(r'\[(?:file|record|doc)[^\]]*\]', '', c.get(k, ''))):
                    grouped = f'{int(tok):,}' if tok.isdigit() and len(tok) > 3 else tok
                    if tok not in hay_n and grouped not in hay and grouped.replace(',', ' ') not in hay:
                        c.setdefault('_unmatched', []).append(f'{k}: {tok}')
            if c.get('_unmatched'):
                print(f'  NUMBER NOT IN ROW {s}: {c["_unmatched"]}', file=sys.stderr)
    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    json.dump({'rows': rows, 'cells': cells, 'verdicts': verdicts, 'completeness': res.get('completeness'), 'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, open(a.out_json, 'w'), indent=1)
    order = sorted(rows, key=lambda s: (ORDER.index(rows[s].get('status', 'screened')) if rows[s].get('status') in ORDER else 99, rows[s].get('name', '')))
    L = []
    L.append(f'% Generated by paper/scripts/dataset_table_all.py on {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")} from the verified workflow rows (reports/dataset_stats_all/rows.json). Do not edit by hand.')
    L.append('\\begin{landscape}')
    L.append('\\begingroup\\scriptsize\\setlength{\\tabcolsep}{3pt}')
    L.append('\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{3.6cm}>{\\raggedright\\arraybackslash}p{3.8cm}>{\\raggedright\\arraybackslash}p{5.3cm}>{\\raggedright\\arraybackslash}p{4.7cm}>{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{3.0cm}@{}}')
    L.append('\\caption{Public datasets found for this study. Three were analysed; the others were screened against the requirements of a governing-equation PINN (shared kinematics and forces, a stated or recoverable physics law, an open licence, a usable distribution shift) and set aside for the stated reason. Values marked $^{\\ast}$ were computed from the data files with our scripts; values marked $^{\\dagger}$ come only from the project screening records; unmarked values are taken from the data descriptor, README or repository page. ``Healthy adults\'\' follows the descriptors\' inclusion criteria. The Dimitrov 2023 results carry the height proxy, the session confound and the kill criterion stated in Table~\\ref{tab:datasets}.}\\label{tab:alldatasets}\\\\')
    L.append('\\toprule')
    L.append('Dataset (repository, licence) & Participants & Signals & Conditions and shift axes & Amount of data & Status here \\\\')
    L.append('\\midrule\\endfirsthead')
    L.append('\\toprule')
    L.append('Dataset (repository, licence) & Participants & Signals & Conditions and shift axes & Amount of data & Status here \\\\')
    L.append('\\midrule\\endhead')
    L.append('\\bottomrule\\endfoot')
    last_status = None
    for s in order:
        r = rows[s]
        if last_status is not None and ORDER.index(r.get('status')) != ORDER.index(last_status) and r.get('status') == 'backup' or (last_status == 'later entry' and r.get('status') != 'later entry'):
            L.append('\\addlinespace')
        last_status = r.get('status')
        c = cells.get(s)
        if c:
            cols = [tex(c['dataset']), tex(c['participants']), tex(c['signals']), tex(c['conditions']), tex(c['amount']), tex(c['status'])]
            if s in ANALYSED:
                # the cells must carry the key numbers computed by paper/scripts/dataset_stats.py
                key = {'cmx7': [st['cmx7']['n_participants'], st['cmx7']['strokes'], st['cmx7']['runs_biodex_physio']],
                       'camargo2021': [st['camargo']['n_subjects'], st['camargo']['n_trials'], st['camargo']['n_frames'], st['camargo']['n_usable']],
                       'dimitrov2023': [st['dimitrov']['n_subjects'], st['dimitrov']['n_trials'], st['dimitrov']['n_frames'], st['dimitrov']['n_usable']]}[s]
                joined = json.dumps(c)
                for n in key:
                    if str(n) not in joined and f'{n:,}' not in joined:
                        print(f'  KEY NUMBER MISSING in {s} cells: {n}', file=sys.stderr)
            cols[0] = '\\textbf{' + cols[0].replace(';', '}\\newline', 1) if ';' in cols[0] else '\\textbf{' + cols[0] + '}'
            if ':' in cols[5]:
                sw, rs = cols[5].split(':', 1)
                cols[5] = f'\\textbf{{{sw.strip()}}}\\newline {rs.strip()}'
            L.append(' & '.join(cols) + ' \\\\')
            L.append('\\addlinespace[2pt]')
            continue
        name = tex(r.get('name'))
        rep = tex(r.get('repository'))
        lic = tex(r.get('licence'))
        col1 = f'\\textbf{{{name}}}\\newline {rep}\\newline {lic}'
        col2 = tex(participants_text(r)) + (f'\\newline {tex(r.get("population"))}' if r.get('population') else '')
        sig = '; '.join(tex(r.get(k)) for k in ['kinematics', 'forces', 'other_signals'] if r.get(k) and r.get(k).lower() not in ('none', 'not verified', 'not applicable', 'n/a'))
        cond = tex(r.get('conditions'))
        if r.get('shift_axes'):
            cond += f'\\newline Shift axes: {tex(r.get("shift_axes"))}'
        amt = tex(r.get('amount'))
        status = tex(r.get('status'))
        reason = tex(r.get('reason'))
        col6 = f'\\textbf{{{status}}}' + (f'\\newline {reason}' if reason and reason != 'not verified' else '')
        L.append(f'{col1} & {col2} & {sig} & {cond} & {amt} & {col6} \\\\')
        L.append('\\addlinespace[2pt]')
    L.append('\\end{longtable}')
    L.append('\\endgroup')
    L.append('\\end{landscape}')
    open(a.out_tex, 'w').write('\n'.join(L) + '\n')
    print(f'{len(rows)} rows ({sum(r["_verified"] for r in rows.values())} refuter-checked, {len(cells)} with condensed cells, {sum(c.get("_checked", False) for c in cells.values())} cell sets checked) -> {a.out_tex}', file=sys.stderr)
    for s, v in verdicts.items():
        if v.get('wrong'):
            print(f'  {s}: {len(v["wrong"])} corrected, {v.get("checked")} checked', file=sys.stderr)


if __name__ == '__main__':
    main()
