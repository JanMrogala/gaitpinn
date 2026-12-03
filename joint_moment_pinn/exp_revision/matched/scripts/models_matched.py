#!/usr/bin/env python3
"""models_matched.py - torch models of the matched physics-layer experiment (PRE_SPEC.md sections 5.1, 6.1, 16.5).

Imports camargo/scripts/models.py unchanged and adds:

  SeqHardPINN (trainer model code 'GB', "TCN + physics layer")
      A models.TCN built with out_dim = 6 in the same construction order as model G (residual blocks first, then the
      linear head), so at the same torch seed the trunk of GB is initialised exactly like G's trunk (gate C3); only the
      last linear layer differs (6 instead of 3 outputs: +3 (channels + 1) parameters, e.g. 611,843 -> 612,230 at
      c128_L4 with 48 inputs).  The physics head has no parameters:
          tau = tau0n[rows] + einsum('stij,stj->sti', Bg[rows], w_hat)
      with tau0n and Bg gathered at the tile OUTPUT rows (the `rows` returned by DeviceData.gather_tiles), never at
      the context rows.  Before the einsum tau0n and Bg are set to 0 at masked positions (apply_physics(mask=...)), so
      a non-finite tau0n/Bg at a position outside the loss mask reaches neither the loss nor the gradient (a guard;
      they are finite on all rows of dataset_a7).  Attributes sequential = windowed = needs_physics = True.
        wrench_sequence(x)                 (S, C, L) -> (S, L - 2 halo, 6)   TCN.forward_sequence (self.conv_impl)
        predict_sequence(x, tau0n, Bg, mask=None)  -> (S, L - 2 halo, 3)     tile path (training, validation,
                                                                             early stopping and prediction)
        forward(x_window, tau0n, Bg) / predict      window path (one centred window per row; gate C2 reference)
        wrench(x_window)                            (B, 6) window path

  apply_physics(tau0n, Bg, w, mask=None)   the head on arbitrary leading shapes (..., 3), (..., 3, 6), (..., 6)

  resolve_hparams_matched(name, hparams)
      models A, B, D, G (camargo) and GB.  GB uses the TCN defaults and requires channels, levels, lr.  Extras in
      {'none', 'tau0', 'Bg', 'all', 'seg', 'segperm'}.  New integer keys val_every_rows, patience_checks, max_checks
      (section 6.1; >= 1; val_every_rows may be null = row mode off).  For models A, B, D, G with neither a new key nor
      a new extra it returns exactly models.resolve_hparams(name, hparams) (gate C1).

  build_model_matched(name, hparams, in_dim)   any of A, B, D, G, GB; camargo models through models.build_model
  wrench(model, x)                             the 6 outputs before the physics layer (B: MLP(x); GB: window path)
  row_mode(hp)                                 True iff hparams carry a non-null val_every_rows (section 6.1)

Uses only torch features available in torch 2.5.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import torch  # noqa: E402

import models as M  # noqa: E402  (camargo/scripts/models.py, unchanged)

N_TARGETS = M.N_TARGETS
N_WRENCH = M.N_WRENCH
MATCHED_MODELS = ('A', 'B', 'D', 'G', 'GB')
TCN_MODELS = ('G', 'GB')
PHYSICS_MODELS = ('B', 'GB')
EXTRA_CHOICES = ('none', 'tau0', 'Bg', 'all', 'seg', 'segperm')
NEW_EXTRAS = ('seg', 'segperm')
N_SEG = 29
EXTRA_COLS = dict(M.EXTRA_COLS, seg=N_SEG, segperm=N_SEG)
CADENCE_KEYS = ('val_every_rows', 'patience_checks', 'max_checks')
IGNORED_IN_ROW_MODE = ('patience', 'max_epochs')


def apply_physics(tau0n, Bg, w, mask=None):
    """tau = tau0n + einsum('...ij,...j->...i', Bg, w).  mask (same leading shape, bool): tau0n and Bg are replaced
    by 0 where mask is False before the einsum (torch.where, so a NaN there reaches neither value nor gradient)."""
    if mask is not None:
        m = mask.to(torch.bool)
        tau0n = torch.where(m.unsqueeze(-1), tau0n, torch.zeros_like(tau0n))
        Bg = torch.where(m.unsqueeze(-1).unsqueeze(-1), Bg, torch.zeros_like(Bg))
    return tau0n + torch.einsum('...ij,...j->...i', Bg, w)


class SeqHardPINN(M.MomentModel):
    """GB: TCN -> w_hat (6, body-weight units) per frame -> tau = tau0n + Bg w_hat per frame (section 5.1)."""

    needs_physics = True
    windowed = True
    sequential = True
    extra_inputs = False
    conv_impl = 'conv'

    def __init__(self, net):
        super().__init__('GB', net)
        if net.head.out_features != N_WRENCH:
            raise ValueError('SeqHardPINN needs a TCN with out_dim %d, got %d' % (N_WRENCH, net.head.out_features))
        self.head = M.PhysicsHead()      # parameter-free; kept for symmetry with HardPINN (not used by the tile path)

    # ---- tile (shared sequence) path
    def wrench_sequence(self, x):
        """(S, C, L) frame sequences -> w_hat (S, L - 2 halo, 6) through TCN.forward_sequence (self.conv_impl)."""
        return self.net.forward_sequence(x, impl=self.conv_impl)

    def predict_sequence(self, x, tau0n=None, Bg=None, mask=None):
        """tau (S, T, 3) of the tile output positions: tau0n (S, T, 3) and Bg (S, T, 3, 6) are the values at the
        tile's output rows (DeviceData.gather_tiles `rows`), T = L - 2 halo; mask (S, T) zeroes them where False."""
        if tau0n is None or Bg is None:
            raise ValueError('model GB needs tau0n and Bg at the tile output rows')
        return apply_physics(tau0n, Bg, self.wrench_sequence(x), mask)

    # ---- window path (one centred window per row; reference of gate C2)
    def wrench(self, x):
        """(B, C, window or offsets span) -> (B, 6) by TCN.forward (centre output)."""
        return self.net(x)

    def predict(self, x, tau0n=None, Bg=None):
        if tau0n is None or Bg is None:
            raise ValueError('model GB needs tau0n and Bg')
        return apply_physics(tau0n, Bg, self.net(x))

    def forward(self, x, tau0n=None, Bg=None):
        return self.predict(x, tau0n, Bg)


def row_mode(hp):
    """Section 6.1: row cadence is active iff val_every_rows is present and not null."""
    return (hp or {}).get('val_every_rows') is not None


def _int_key(hp, k):
    v = hp[k]
    if v is None:
        return None
    if isinstance(v, bool) or float(v) != int(float(v)):
        raise ValueError('hparam %s must be an integer, got %r' % (k, v))
    v = int(float(v))
    if v < 1:
        raise ValueError('hparam %s must be >= 1, got %d' % (k, v))
    return v


def resolve_hparams_matched(name, hparams):
    """hparams with defaults filled and types checked (section 16.5).

    A, B, D, G with no new key and no new extra: exactly models.resolve_hparams(name, hparams).  GB: the TCN defaults
    (models.resolve_hparams('G', ...)).  'seg'/'segperm' extras are validated here (camargo's resolver knows only
    none/tau0/Bg/all).  Row mode (val_every_rows not null) requires patience_checks and max_checks."""
    if name not in MATCHED_MODELS:
        raise ValueError('unknown model %r: train_matched.py handles %s' % (name, MATCHED_MODELS))
    hp_in = dict(hparams or {})
    new_keys = [k for k in CADENCE_KEYS if k in hp_in]
    extra = hp_in.get('extra')
    if extra is not None and (not isinstance(extra, str) or extra not in EXTRA_CHOICES):
        raise ValueError('hparam extra must be one of %s, got %r' % (EXTRA_CHOICES, extra))
    new_extra = extra in NEW_EXTRAS
    if name != 'GB' and not new_keys and not new_extra:
        return M.resolve_hparams(name, hp_in)
    base = {k: v for k, v in hp_in.items() if k not in CADENCE_KEYS}
    if new_extra:
        base.pop('extra')
    hp = M.resolve_hparams('G' if name == 'GB' else name, base)
    if new_extra:
        hp['extra'] = extra
    for k in new_keys:
        hp[k] = _int_key(hp_in, k)
    if row_mode(hp):
        missing = [k for k in ('patience_checks', 'max_checks') if hp.get(k) is None]
        if missing:
            raise ValueError('row mode (val_every_rows %r) needs %s' % (hp['val_every_rows'], missing))
    return hp


def extra_of(name, hp):
    """Extra-column set of a run: hparams['extra'] if present, else 'all' for D, 'none' otherwise."""
    return M.extra_of(name, hp)


def input_dim(name, n_features, hp=None):
    """Network input width: base features + the extra columns of extra_of(name, hp)."""
    return int(n_features) + EXTRA_COLS[extra_of(name, hp)]


def build_model_matched(name, hparams, in_dim):
    """Model `name` (A, B, D, G, GB) with resolved hparams; in_dim = width of the network input vector.

    Camargo models go through models.build_model unchanged (bitwise C1); a 'seg'/'segperm' extra is hidden from it
    (it validates extras) and set on the model afterwards.  GB: models.TCN(out_dim=6) wrapped in SeqHardPINN, created
    exactly as G creates its TCN, so the trunk initialisation at a given torch seed equals G's (C3)."""
    hp = resolve_hparams_matched(name, hparams)
    xs = extra_of(name, hp)
    if name == 'GB':
        net = M.TCN(in_ch=in_dim, channels=hp['channels'], levels=hp['levels'], kernel=hp['kernel'],
                    window=hp['window'], out_dim=N_WRENCH)
        model = SeqHardPINN(net)
        model.tile_len = int(hp['tile_len'])
        model.extra_inputs = xs != 'none'
        model.extra_set = xs
        return model
    base = {k: v for k, v in hp.items() if k not in CADENCE_KEYS}
    if xs in NEW_EXTRAS:
        base.pop('extra')
    model = M.build_model(name, base, in_dim)
    model.extra_inputs = xs != 'none'
    model.extra_set = xs
    return model


def wrench(model, x):
    """The 6 outputs before the physics layer: B MLP(x) (B, 6); GB window path TCN(x_window) (B, 6)."""
    if not hasattr(model, 'wrench'):
        raise ValueError('model %s has no wrench output' % getattr(model, 'model_name', '?'))
    return model.wrench(x)


count_params = M.count_params


def describe(model):
    """One-line description for logs (camargo describe(); GB adds the physics head)."""
    s = M.describe(model)
    if isinstance(model, SeqHardPINN):
        s += '; physics head tau = tau0n + Bg w_hat at the tile output rows'
    return s


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Models of the matched experiment (PRE_SPEC.md 16.5); import only. '
                                             '--describe prints the parameter counts of G and GB on the TCN grid.')
    ap.add_argument('--describe', action='store_true')
    ap.add_argument('--in-dim', type=int, default=48)
    a = ap.parse_args()
    if a.describe:
        for cid, hp in MC.TCN_GRID:
            torch.manual_seed(0)
            g = build_model_matched('G', hp, a.in_dim)
            torch.manual_seed(0)
            gb = build_model_matched('GB', hp, a.in_dim)
            print('%s: G %d, GB %d parameters (difference %d = 3 (c + 1) = %d)'
                  % (cid, count_params(g), count_params(gb), count_params(gb) - count_params(g),
                     3 * (hp['channels'] + 1)))
    else:
        ap.print_help()
