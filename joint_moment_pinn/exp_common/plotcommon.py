"""plotcommon.py - shared matplotlib style of the exp_* figures (the Dimitrov plots_dim.py style)."""
import json, math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ARM_COLOR = {'A': '#2a78d6', 'B': '#eb6834', 'D': '#eda100', 'E': '#e87ba4', 'G': '#6250d6', 'A@B': '#2a78d6',
             'tau0n': '#898781', 'trivial': '#c3c2b7'}
ARM_NAME = {'A': 'A physics-off MLP', 'B': 'B hard-ID PINN', 'D': 'D physics-features MLP', 'E': 'E kernel ridge',
            'G': 'G TCN', 'A@B': "A at B's config"}
ARM_LS = {'A@B': '--'}
SPLIT_SHORT = {'val': 'validation', 'test_primary': 'ramps', 'test_secondary': 'stairs'}
# validation splits are lab-specific activity mixes (exp_transfer PRE_SPEC note 2(c)): Camargo treadmill + level ground on the
# held-out subjects AB10, AB15, AB20, AB27; Dimitrov walk, sidestep, sit-stand-walk and stand-to-walk on P03 + P08
SPLIT_NAME = {'camargo': {'val': 'validation (treadmill + level ground)', 'test_primary': 'ramps (test_primary)',
                          'test_secondary': 'stairs (test_secondary)'},
              'dimitrov': {'val': 'validation (walk, sidestep, sit-stand-walk, stand-to-walk; P03 + P08)', 'test_primary': 'ramps (test_primary)',
                           'test_secondary': 'stairs (test_secondary)'}}
DIM_CAVEAT = ('(dim) Dimitrov 2023 caveat as stated in the report: Step-24 kill criterion (underpowered), hip-to-ankle height proxy, '
              'level versus ramp/stair session confound.')
DATASET_SHORT = {'camargo': 'Camargo 2021', 'dimitrov': 'Dimitrov 2023'}
SURFACE, INK, INK2, INK3, GRID, BASELINE = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
FLAG = '#e34948'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'axes.edgecolor': BASELINE, 'axes.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
    'text.color': INK, 'axes.titlecolor': INK, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False,
    'axes.axisbelow': True,
})


def fin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def style(ax, ygrid=True, xgrid=False):
    ax.grid(axis='y', visible=ygrid)
    ax.grid(axis='x', visible=xgrid)
    ax.set_axisbelow(True)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(BASELINE)


def save(fig, out, name, captions, caption, values=None):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    captions[name] = dict(caption=caption, values=values) if values is not None else dict(caption=caption)
    print('wrote', path)


def arm_handles(arms, variant_marker=None):
    hs = []
    for a in arms:
        base = a.split('+')[0].split('-')[0]
        c = ARM_COLOR.get(base, INK3)
        hs.append(Line2D([], [], marker='o', color=c, linestyle=ARM_LS.get(a, '-'), linewidth=2, markersize=6,
                         markerfacecolor='white' if a == 'A@B' else c, markeredgewidth=1.4, label=ARM_NAME.get(a, a)))
    return hs


def write_figures_json(out, captions, extra=None):
    doc = dict(figures=captions)
    if extra:
        doc.update(extra)
    with open(os.path.join(out, 'figures.json'), 'w') as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    print('wrote', os.path.join(out, 'figures.json'))


def point_ci(ax, r, pos, color, horizontal=True, ok=True, ms=5, key=None, mfc=None):
    """Draw one statistic (dict with 'ratio' or 'rmse', 'ci95', optional 'ci_read', 'per_subject_ratio' / 'per_subject_rmse').
    With the CI read: point with the 95 % CI bar (cross and faded when ok is False = not read because a gate failed).
    With ci_read False (two-subject rule): the per-subject values as small dots and the pooled value as a bar marker,
    no CI.  mfc (e.g. 'white') draws an open point and open per-subject dots (A@B).  Returns the plotted value or None."""
    v = r.get(key) if key else r.get('ratio', r.get('rmse'))
    if not fin(v):
        return None
    v = float(v)
    ci = r.get('ci95') or [None, None]
    if r.get('ci_read', True) and fin(ci[0]) and fin(ci[1]):
        err = [[v - float(ci[0])], [float(ci[1]) - v]]
        kw = dict(fmt='o' if ok else 'x', ms=ms if ok else ms + 1.5, capsize=2.5, color=color, lw=1.3, alpha=1.0 if ok else 0.5)
        if mfc is not None and ok:
            kw.update(mfc=mfc, mec=color, mew=1.4)
        if horizontal:
            ax.errorbar([v], [pos], xerr=err, **kw)
        else:
            ax.errorbar([pos], [v], yerr=err, **kw)
        return v
    ps = [float(p) for p in (r.get('per_subject_ratio') or r.get('per_subject_rmse') or []) if fin(p)]
    dot = dict(s=13, alpha=0.75 if ok else 0.4, zorder=3)
    dot.update(dict(facecolors='none', edgecolors=color, linewidths=0.9) if mfc is not None else dict(color=color, edgecolors='none'))
    if horizontal:
        ax.scatter(ps, [pos] * len(ps), **dot)
        ax.plot([v], [pos], marker='|' if ok else 'x', ms=10 if ok else 7, mew=1.6, color=color, ls='none', zorder=4, alpha=1.0 if ok else 0.5)
    else:
        ax.scatter([pos] * len(ps), ps, **dot)
        ax.plot([pos], [v], marker='_' if ok else 'x', ms=10 if ok else 7, mew=1.6, color=color, ls='none', zorder=4, alpha=1.0 if ok else 0.5)
    return v


TWO_SUBJECT_LEGEND = 'two subjects: per-subject values (dots) and pooled value (bar), no CI'

from matplotlib.legend import Legend  # noqa: E402
from matplotlib.legend_handler import HandlerBase  # noqa: E402


class TwoSubjectGlyph:
    """Legend-only handle of the two-subject rule: two small dots (per-subject values) and the pooled marker (bar by default).
    horizontal: dots side by side (forest plots, pooled marker '|'); hollow: open dots; diamond: white diamond on the pooled bar;
    pooled_mfc: face colour of a filled pooled marker such as 'D' or 'o' ('white' = hollow)."""

    def __init__(self, label=None, color=INK2, pooled='_', horizontal=False, hollow=False, diamond=False, pooled_mfc=None):
        self.label = label or TWO_SUBJECT_LEGEND
        self.color, self.pooled, self.horizontal = color, pooled, horizontal
        self.hollow, self.diamond, self.pooled_mfc = hollow, diamond, pooled_mfc

    def get_label(self):
        return self.label


class _TwoSubjectHandler(HandlerBase):
    def create_artists(self, legend, oh, xdescent, ydescent, width, height, fontsize, trans):
        xc, yc = -xdescent + width / 2.0, (height - ydescent) / 2.0
        c = oh.color
        if oh.horizontal:
            dx, dy = [xc - 0.32 * width, xc + 0.32 * width], [yc, yc]
        else:
            bar = oh.pooled in ('_', '|')
            half = 0.42 * height if bar else 0.5 * (height + ydescent)  # the box spans -ydescent .. height
            dx, dy = [xc - 0.10 * width, xc + 0.10 * width], [yc + half, yc - half]
        bar = oh.pooled in ('_', '|')
        dots = Line2D(dx, dy, marker='o', ms=3.2 if bar else 2.8, ls='none', color=c, alpha=0.85, mfc='white' if oh.hollow else c, mec=c, mew=0.9)
        pooled = Line2D([xc], [yc], marker=oh.pooled, ms=9 if bar else 4.5, mew=1.6, ls='none', color=c,
                        mfc=c if oh.pooled_mfc is None else oh.pooled_mfc, mec=c)
        arts = [dots, pooled]
        if oh.diamond:
            arts.append(Line2D([xc], [yc], marker='D', ms=3.4, mfc='white', mec=c, mew=0.9, ls='none'))
        for a in arts:
            a.set_transform(trans)
        return arts


Legend.update_default_handler_map({TwoSubjectGlyph: _TwoSubjectHandler()})


def _glyph_handleheight(handles, default=1.6):
    """Handle-box height for legends with two-subject glyphs: taller when the pooled marker is a filled point, not a bar."""
    glyphs = [h for h in handles if isinstance(h, TwoSubjectGlyph)]
    if not glyphs:
        return None
    return 2.0 if any(g.pooled not in ('_', '|') for g in glyphs) else default


def two_subject_handles(color=INK2, label=None, **kw):
    """One legend handle for the two-subject rule (see TwoSubjectGlyph for the keyword options)."""
    return [TwoSubjectGlyph(label, color, **kw)]


def panel_legend(ax, handles, loc='upper right', fontsize=6.5, **kw):
    """Small legend inside one panel (used for the two-subject rule in the panel it applies to), on a light frame."""
    kw.setdefault('handleheight', _glyph_handleheight(handles) or 1.6)
    kw.setdefault('handlelength', 2.4)
    return ax.legend(handles=handles, loc=loc, fontsize=fontsize, frameon=True, framealpha=0.85, edgecolor='none', facecolor=SURFACE, **kw)


def pad_top(ax, frac=0.3):
    """Extra head room above the data of one panel (layout only) so a panel legend does not sit on the points."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))


# ---- layout utilities added 2026-11-02 after the final evaluation (layout only: titles, legend placement, tick labels) ----
import textwrap  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, NullFormatter  # noqa: E402


def title2(ax, line1, line2, extra=None, width=44, fontsize=9):
    """Panel title on several lines: line1 (dataset or direction), line2 (split) wrapped at `width` characters, optional extra."""
    parts = [line1] + textwrap.wrap(str(line2), width, break_on_hyphens=False) +         (textwrap.wrap(str(extra), width, break_on_hyphens=False) if extra else [])
    ax.set_title('\n'.join(parts), fontsize=fontsize)


def bottom_legend(fig, handles, ncol=None, fontsize=7, **kw):
    """One legend for the whole figure, centred below the panels (outside every axes); tight_layout keeps room for it."""
    n = len(handles)
    ncol = ncol or min(n, 4)
    rows = max(1, math.ceil(n / ncol))
    hh = _glyph_handleheight(handles)
    if hh:
        kw.setdefault('handleheight', hh)
        kw.setdefault('handlelength', 2.4)
    fig.legend(handles=handles, loc='lower center', ncol=ncol, fontsize=fontsize, frameon=False, bbox_to_anchor=(0.5, -0.01), **kw)
    row_in = max(0.17, kw.get('handleheight', 1.0) * fontsize * 1.2 / 72.0)  # inches per legend row
    pad = (0.10 + row_in * rows) / float(fig.get_size_inches()[1])
    fig.tight_layout(rect=(0, pad, 1, 1))


def plain_log_ticks(ax, axis='x', ticks=None):
    """Plain-number tick labels on a log axis (no 8x10^-1 mathtext); ticks chosen from the current limits, minor ticks off.
    ticks: fixed candidate list (those inside the limits are used when at least three fit; otherwise the automatic choice)."""
    a = ax.xaxis if axis == 'x' else ax.yaxis
    lo, hi = ax.get_xlim() if axis == 'x' else ax.get_ylim()
    span = hi / lo if lo > 0 else 10.0
    fixed = [t for t in (ticks or []) if lo <= t <= hi]
    if len(fixed) >= 3:
        # labels closer than 9 % of the axis width would touch: keep the rounder value (1, then 2 / 0.5, then 1.5 / 3, ...)
        prio = {1.0: 0, 2.0: 1, 0.5: 1, 3.0: 2, 1.5: 2, 0.8: 3, 1.25: 3, 0.7: 4, 0.6: 4, 0.9: 5, 1.1: 5}
        gap = 0.09 * math.log(hi / lo)
        chosen = []
        for t in sorted(fixed, key=lambda v: (prio.get(v, 9), v)):
            if all(abs(math.log(t / c)) >= gap for c in chosen):
                chosen.append(t)
        fixed = sorted(chosen)
        cands = fixed
    elif span < 1.3:
        cands = [round(0.5 + 0.05 * i, 2) for i in range(0, 41)]
    elif span < 2.2:
        cands = [round(0.3 + 0.1 * i, 1) for i in range(0, 28)]
    elif span < 5:
        cands = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    else:
        cands = [0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 4.0, 5.0, 8.0, 10.0, 20.0]
    ticks = [c for c in cands if lo <= c <= hi]
    while len(ticks) > 8 and cands is not fixed:
        ticks = ticks[::2]
    if lo <= 1.0 <= hi and 1.0 not in ticks:
        ticks = sorted(ticks + [1.0])
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, p: f'{v:g}'))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
    if axis == 'x':
        ax.set_xlim(lo, hi)
    else:
        ax.set_ylim(lo, hi)
