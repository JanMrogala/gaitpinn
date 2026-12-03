#!/usr/bin/env python3
"""Torch models of the Camargo joint-moment experiment (PRE_SPEC Models section, A1 item 1).

Every model receives the 56 standardised features (data_loading.py) and predicts the three
right-leg sagittal moments (hip_flexion_r, knee_angle_r, ankle_angle_r) in N m/kg.

  A       MLP -> tau (3)
  B       hard-ID PINN: MLP -> w_hat (6, body-weight units) -> tau = tau0n + Bg @ w_hat
  C       soft PINN: MLP -> (tau_hat 3, w_hat 6); loss = MSE(tau_hat, Y)
          + lam * mean((tau_hat - tau0n - Bg @ w_hat)^2); prediction = tau_hat
  D       MLP on 56 features + 21 standardised physics inputs (tau0n, Bg flattened) -> tau (3)
  G       TCN on a centred 201-frame window of the same trial -> tau (3) of the centre frame
          (trained and evaluated through the equivalent shared sequence computation, below)
  oracle  tau = tau0n + Bg @ w_bw (measured wrench), no parameters

MLP(in_dim, out_dim, hidden, depth): `depth` hidden layers Linear(., hidden) + ReLU, then a
linear output layer; PyTorch default initialisation.

TCN(in_ch, channels, levels, kernel=5, window=201): `levels` residual blocks with dilations
1, 2, 4, ..., 2**(levels-1); a block is conv(k, d) -> ReLU -> conv(k, d), plus the block input
(1x1 conv when the channel count changes), then ReLU.  Convolutions are non-causal (centred
taps) with zero padding at the WINDOW edges (the 'same' convolution of the 201-frame window);
the output is a linear layer on the last block's features at the centre frame.  Receptive field
1 + 2 (k - 1) (2**levels - 1) frames = 2 halo + 1 (kernel 5: 57 for 3 levels, 121 for 4; 249 for
5 and 505 for 6, more than the window).  For speed, forward() computes each layer only at the
positions the centre output depends on; forward_reference() is the plain full-window computation
and gives the same output (tested).  TCN.offsets is the window range (relative to the centre) the
output depends on, so callers may gather only those frames.

Shared sequence computation (forward_sequence, used by train.py for G).  When the receptive field
fits in the window (TCN.halo = (receptive_field - 1) / 2 <= centre = 100, i.e. levels <= 4 at
kernel 5), the window's zero padding never reaches the centre output, so the centre output of the
window of frame t equals a stack of VALID (unpadded) convolutions applied to frames t - halo ..
t + halo of the trial (edge-replicated at trial ends, as the windows are).  forward_sequence(x)
applies that valid stack to a whole frame sequence x (S, in_ch, L) at once and returns the outputs
of all L - 2 halo interior positions, (S, L - 2 halo, out_dim): every frame is computed once
instead of once per window that contains it.  Its output at position j equals forward() /
forward_reference() on the window centred on frame j + halo (tests/test_tcn_sequence.py: <= 1e-9 in
float64).  For halo > centre the window's zero padding enters the centre output and no shared
computation exists: forward_sequence raises ValueError (levels >= 5 at kernel 5 and window 201).
forward_sequence(x, impl='gemm') computes the same valid convolutions as one matrix product per
conv (the kernel taps' shifted slices stacked along the channels, times the reshaped weight; no
convolution library call; same parameters, same result up to float rounding, tested) - an
alternative for GPUs whose convolution library is slow for these shapes (train.py: environment
variable CAMARGO_TCN_CONV=gemm; default 'conv' = nn.Conv1d).

build_model(name, hparams, in_dim) builds any of these; in_dim is the width of the input vector
the network receives (56 for A, B, C and G; 77 = 56 + 21 for D; ignored for the oracle).
Uses only torch features available in torch 2.5.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

N_TARGETS = 3
N_WRENCH = 6
N_EXTRA = N_TARGETS + N_TARGETS * N_WRENCH
TORCH_MODELS = ('A', 'B', 'C', 'D', 'G', 'oracle')
MLP_DEFAULTS = {'wd': 1e-5, 'batch': 4096, 'patience': 10, 'max_epochs': 60}
TCN_DEFAULTS = {'kernel': 5, 'window': 201, 'wd': 1e-5, 'batch': 1024, 'patience': 10,
                'max_epochs': 60, 'tile_len': 64}
REQUIRED = {'A': ('hidden', 'depth', 'lr'), 'B': ('hidden', 'depth', 'lr'),
            'C': ('hidden', 'depth', 'lr', 'lam'), 'D': ('hidden', 'depth', 'lr'),
            'G': ('channels', 'levels', 'lr'), 'oracle': ()}
INT_KEYS = ('hidden', 'depth', 'batch', 'patience', 'max_epochs', 'channels', 'levels', 'kernel',
            'window', 'eval_batch', 'tile_len')
FLOAT_KEYS = ('lr', 'wd', 'lam')
# optional hparam 'extra': which of the 21 physics columns (tau0n 3 + Bg 18) are appended to the
# 48 features; not in the defaults (runs without the key keep their fingerprint); the implied
# value is 'all' for D and 'none' otherwise (exp_physinputs).
EXTRA_CHOICES = ('none', 'tau0', 'Bg', 'all')
EXTRA_COLS = {'none': 0, 'tau0': N_TARGETS, 'Bg': N_TARGETS * N_WRENCH, 'all': N_EXTRA}
OUT_DIM = {'A': N_TARGETS, 'B': N_WRENCH, 'C': N_TARGETS + N_WRENCH, 'D': N_TARGETS}


def resolve_hparams(name, hparams):
    """hparams with the defaults of the model filled in and types checked."""
    if name not in REQUIRED:
        raise ValueError(f'unknown torch model {name!r}: train.py handles {TORCH_MODELS} '
                         '(E, F and H are scikit-learn models)')
    if name == 'oracle':
        return {}
    hp = dict(TCN_DEFAULTS if name == 'G' else MLP_DEFAULTS)
    hp.update(hparams or {})
    missing = [k for k in REQUIRED[name] if k not in hp]
    if missing:
        raise ValueError(f'model {name}: hparams lack {missing}')
    for k in INT_KEYS:
        if k in hp:
            v = hp[k]
            if isinstance(v, bool) or float(v) != int(float(v)):
                raise ValueError(f'hparam {k} must be an integer, got {v!r}')
            hp[k] = int(float(v))
    for k in FLOAT_KEYS:
        if k in hp:
            hp[k] = float(hp[k])
    for k in ('batch', 'patience', 'channels', 'levels', 'kernel', 'window', 'hidden', 'tile_len'):
        if k in hp and hp[k] < 1:
            raise ValueError(f'hparam {k} must be >= 1, got {hp[k]}')
    for k in ('depth', 'max_epochs'):
        if k in hp and hp[k] < 0:
            raise ValueError(f'hparam {k} must be >= 0, got {hp[k]}')
    if 'extra' in hp:
        if not isinstance(hp['extra'], str) or hp['extra'] not in EXTRA_CHOICES:
            raise ValueError(f'hparam extra must be one of {EXTRA_CHOICES}, got {hp["extra"]!r}')
    return hp


def extra_of(name, hparams):
    """The extra-column set of a run: hparams['extra'] if present, else 'all' for D, 'none' otherwise."""
    hp = hparams or {}
    return hp['extra'] if 'extra' in hp else ('all' if name == 'D' else 'none')


CONV_IMPLS = ('conv', 'gemm')


def valid_conv_gemm(conv, x, dilation):
    """The valid (unpadded) dilated convolution of nn.Conv1d `conv` on x (S, cin, L) as one matrix
    product: the k shifted slices x[..., j d : j d + L_out] stacked along the channels (S, k cin,
    L_out) times the weight reshaped tap-major to (cout, k cin), plus the bias."""
    k = conv.kernel_size[0]
    n_out = x.shape[-1] - dilation * (k - 1)
    if k == 1:
        cols, w = x, conv.weight[:, :, 0]
    else:
        cols = torch.cat([x[..., j * dilation:j * dilation + n_out] for j in range(k)], dim=1)
        w = conv.weight.permute(0, 2, 1).reshape(conv.out_channels, k * conv.in_channels)
    y = torch.matmul(w, cols)
    return y if conv.bias is None else y + conv.bias.unsqueeze(1)


def tcn_halo(kernel, levels):
    """Receptive-field half-width of TCN(kernel, levels): sum over the two convs of every block of
    dilation (kernel - 1) / 2 (kernel 5: 28 for 3 levels, 60 for 4, 124 for 5, 252 for 6)."""
    return int(sum(2 * (2 ** i) * ((kernel - 1) // 2) for i in range(levels)))


def input_dim(name, n_features, hparams=None):
    """Width of the network input for model `name` given the base feature count (48): plus the
    extra columns of extra_of(name, hparams) (21 for D by default)."""
    return n_features + EXTRA_COLS[extra_of(name, hparams)]


class MLP(nn.Module):
    """`depth` hidden layers of width `hidden` with ReLU, then a linear output layer."""

    def __init__(self, in_dim, out_dim, hidden, depth):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.layers = nn.Sequential(*layers)
        self.in_dim, self.out_dim, self.hidden, self.depth = in_dim, out_dim, hidden, depth

    def forward(self, x):
        return self.layers(x)


class PhysicsHead(nn.Module):
    """tau = tau0n + Bg @ w (no parameters); tau0n (B, 3), Bg (B, 3, 6), w (B, 6)."""

    def forward(self, tau0n, Bg, w):
        return tau0n + torch.einsum('bij,bj->bi', Bg, w)


class TemporalBlock(nn.Module):
    """conv(k, d) -> ReLU -> conv(k, d), residual (1x1 conv if cin != cout), ReLU.  The convs
    have no built-in padding; TCN supplies the zero padding of the window edges."""

    def __init__(self, cin, cout, kernel, dilation):
        super().__init__()
        self.dilation = dilation
        self.conv1 = nn.Conv1d(cin, cout, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(cout, cout, kernel, dilation=dilation)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None


class TCN(nn.Module):
    """Non-causal dilated residual TCN over a centred window; output at the centre frame.

    Input (B, in_ch, window), or (B, in_ch, offsets[1] - offsets[0] + 1) holding only the window
    positions centre + offsets[0] .. centre + offsets[1] that the output depends on.
    """

    def __init__(self, in_ch=56, channels=64, levels=4, kernel=5, window=201, out_dim=N_TARGETS):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f'kernel must be odd and >= 1, got {kernel}')
        if window < 1 or window % 2 == 0:
            raise ValueError(f'window must be odd and >= 1, got {window}')
        if levels < 1:
            raise ValueError(f'levels must be >= 1, got {levels}')
        self.in_ch, self.channels, self.levels = in_ch, channels, levels
        self.kernel, self.window = kernel, window
        self.centre = (window - 1) // 2
        self.dilations = [2 ** i for i in range(levels)]
        blocks, cin = [], in_ch
        for d in self.dilations:
            blocks.append(TemporalBlock(cin, channels, kernel, d))
            cin = channels
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(channels, out_dim)
        # Crop plan.  Conv j (two per block) has half-width hw_j = d_j (k - 1) / 2.  Its output is
        # needed at window positions centre +- r_out_j, where r_out_j = sum of the half-widths of
        # the later convs (0 for the last), and it reads centre +- (r_out_j + hw_j).  Positions are
        # clipped to [0, window - 1]; the zero padding outside the window is added explicitly
        # (lp, rp), so every computed value equals the full 'same'-padded computation.
        hws = []
        for d in self.dilations:
            hws += [d * (kernel - 1) // 2] * 2
        r_out, r = [0] * len(hws), 0
        for j in range(len(hws) - 1, -1, -1):
            r_out[j] = r
            r += hws[j]
        self.receptive_field = 2 * r + 1
        self.halo = int(r)                   # = tcn_halo(kernel, levels)
        c, last = self.centre, window - 1
        plan = []
        for j, hw in enumerate(hws):
            r_in = r_out[j] + hw
            a_in, b_in = max(0, c - r_in), min(last, c + r_in)
            a_out, b_out = max(0, c - r_out[j]), min(last, c + r_out[j])
            plan.append((a_in, b_in, a_out, b_out, a_in - (a_out - hw), (b_out + hw) - b_in))
        self._plan = plan
        self.in_lo, self.in_hi = plan[0][0], plan[0][1]
        self.offsets = (self.in_lo - c, self.in_hi - c)

    def forward(self, x):
        n = x.shape[-1]
        if n == self.window:
            x = x[..., self.in_lo:self.in_hi + 1]
        elif n != self.in_hi - self.in_lo + 1:
            raise ValueError(f'TCN input length {n}: expected {self.window} or '
                             f'{self.in_hi - self.in_lo + 1}')
        for i, blk in enumerate(self.blocks):
            p1, p2 = self._plan[2 * i], self._plan[2 * i + 1]
            h = F.relu(blk.conv1(F.pad(x, (p1[4], p1[5]))))
            h = blk.conv2(F.pad(h, (p2[4], p2[5])))
            off, length = p2[2] - p1[0], p2[3] - p2[2] + 1
            res = x[..., off:off + length]
            if blk.down is not None:
                res = blk.down(res)
            x = F.relu(h + res)
        return self.head(x[..., 0])          # x now covers only the centre position

    def forward_sequence(self, x, impl='conv'):
        """Shared computation over whole sequences: x (S, in_ch, L) -> (S, L - 2 halo, out_dim).

        Every block uses VALID convolutions (no padding) and the residual branch is cropped to the
        conv output, so output position j depends on input positions j .. j + 2 halo only and
        equals the centre output of the window whose positions centre - halo .. centre + halo are
        x[..., j:j + 2 halo + 1].  Requires halo <= centre (otherwise the window's zero padding
        enters the centre output and forward() is not a function of these frames alone).
        impl: 'conv' (nn.Conv1d) or 'gemm' (valid_conv_gemm: one matrix product per conv)."""
        if impl not in CONV_IMPLS:
            raise ValueError(f'impl must be one of {CONV_IMPLS}, got {impl!r}')
        if self.halo > self.centre:
            raise ValueError(f'forward_sequence: receptive field {self.receptive_field} (levels '
                             f'{self.levels}, kernel {self.kernel}) exceeds the window {self.window}'
                             f' (halo {self.halo} > centre {self.centre}); the window zero padding '
                             'enters the output, so no shared sequence computation exists')
        if x.dim() != 3 or x.shape[1] != self.in_ch:
            raise ValueError(f'forward_sequence needs (S, {self.in_ch}, L), got {tuple(x.shape)}')
        if x.shape[-1] < 2 * self.halo + 1:
            raise ValueError(f'forward_sequence: length {x.shape[-1]} < 2 halo + 1 = '
                             f'{2 * self.halo + 1}')
        conv = (lambda m, z, d: m(z)) if impl == 'conv' else valid_conv_gemm
        for blk in self.blocks:
            hw = blk.dilation * (self.kernel - 1) // 2
            h = F.relu(conv(blk.conv1, x, blk.dilation))
            h = conv(blk.conv2, h, blk.dilation)
            res = x[..., 2 * hw:2 * hw + h.shape[-1]]
            if blk.down is not None:
                res = conv(blk.down, res, 1)
            x = F.relu(h + res)
        return self.head(x.transpose(1, 2))

    def forward_reference(self, x):
        """Plain computation over the full window ('same' zero padding); for tests."""
        if x.shape[-1] != self.window:
            raise ValueError(f'forward_reference needs the full window ({self.window})')
        for blk in self.blocks:
            hw = blk.dilation * (self.kernel - 1) // 2
            h = F.relu(F.conv1d(x, blk.conv1.weight, blk.conv1.bias, padding=hw, dilation=blk.dilation))
            h = F.conv1d(h, blk.conv2.weight, blk.conv2.bias, padding=hw, dilation=blk.dilation)
            res = x if blk.down is None else blk.down(x)
            x = F.relu(h + res)
        return self.head(x[..., self.centre])


class MomentModel(nn.Module):
    """Common interface: predict(x, tau0n, Bg) -> tau (B, 3) in N m/kg and
    loss(x, y, tau0n, Bg) -> (scalar loss, {component: scalar}).

    needs_physics: tau0n and Bg rows are needed (B, C); windowed: x is a (B, C, L) window (G);
    extra_inputs: x carries the 21 model-D columns (D); sequential: train.py trains and predicts
    through the shared sequence computation predict_sequence (G; TCN.forward_sequence)."""

    needs_physics = False
    windowed = False
    extra_inputs = False
    sequential = False

    def __init__(self, name, net):
        super().__init__()
        self.model_name = name
        self.net = net

    @property
    def window_offsets(self):
        return self.net.offsets if self.windowed else None

    def predict(self, x, tau0n=None, Bg=None):
        raise NotImplementedError

    def forward(self, x, tau0n=None, Bg=None):
        return self.predict(x, tau0n, Bg)

    def loss(self, x, y, tau0n=None, Bg=None):
        mse = torch.mean((self.predict(x, tau0n, Bg) - y) ** 2)
        return mse, {'mse': mse}


class DirectModel(MomentModel):
    """A, D and G: the network outputs tau directly."""

    def __init__(self, name, net, windowed=False, extra_inputs=False, sequential=False):
        super().__init__(name, net)
        self.windowed = windowed
        self.extra_inputs = extra_inputs
        self.sequential = sequential

    def predict(self, x, tau0n=None, Bg=None):
        return self.net(x)

    conv_impl = 'conv'

    def predict_sequence(self, x):
        """G: (S, C, L) frame sequences -> (S, L - 2 halo, 3) (TCN.forward_sequence with
        self.conv_impl, 'conv' unless set)."""
        if not self.sequential:
            raise ValueError(f'model {self.model_name} has no sequence computation')
        return self.net.forward_sequence(x, impl=self.conv_impl)


class HardPINN(MomentModel):
    """B: tau = tau0n + Bg @ w_hat with w_hat = MLP(x) (6, body-weight units)."""

    needs_physics = True

    def __init__(self, net):
        super().__init__('B', net)
        self.head = PhysicsHead()

    def wrench(self, x):
        return self.net(x)

    def predict(self, x, tau0n=None, Bg=None):
        if tau0n is None or Bg is None:
            raise ValueError('model B needs tau0n and Bg')
        return self.head(tau0n, Bg, self.net(x))


class SoftPINN(MomentModel):
    """C: MLP -> (tau_hat, w_hat); loss = MSE(tau_hat, y) + lam mean((tau_hat - tau0n - Bg w_hat)^2)."""

    needs_physics = True

    def __init__(self, net, lam):
        super().__init__('C', net)
        self.lam = float(lam)
        self.head = PhysicsHead()

    def outputs(self, x):
        out = self.net(x)
        return out[:, :N_TARGETS], out[:, N_TARGETS:N_TARGETS + N_WRENCH]

    def predict(self, x, tau0n=None, Bg=None):
        return self.outputs(x)[0]

    def loss(self, x, y, tau0n=None, Bg=None):
        if tau0n is None or Bg is None:
            raise ValueError('model C needs tau0n and Bg for its penalty')
        tau_hat, w_hat = self.outputs(x)
        mse = torch.mean((tau_hat - y) ** 2)
        penalty = torch.mean((tau_hat - self.head(tau0n, Bg, w_hat)) ** 2)
        return mse + self.lam * penalty, {'mse': mse, 'penalty': penalty}


class Oracle(nn.Module):
    """tau = tau0n + Bg @ w_bw with the measured wrench; no parameters, no learning."""

    model_name = 'oracle'
    needs_physics = True
    windowed = False
    extra_inputs = False
    sequential = False

    def __init__(self):
        super().__init__()
        self.head = PhysicsHead()

    def forward(self, tau0n, Bg, w_bw):
        return self.head(tau0n, Bg, w_bw)

    predict = forward


def build_model(name, hparams, in_dim):
    """Model `name` (A, B, C, D, G, oracle) with hparams (defaults filled by resolve_hparams);
    in_dim = width of the input vector of the network (56; 77 for D)."""
    hp = resolve_hparams(name, hparams)
    if name == 'oracle':
        return Oracle()
    xs = extra_of(name, hp)
    if name == 'G':
        net = TCN(in_ch=in_dim, channels=hp['channels'], levels=hp['levels'], kernel=hp['kernel'],
                  window=hp['window'], out_dim=N_TARGETS)
        model = DirectModel('G', net, windowed=True, sequential=True, extra_inputs=xs != 'none')
        model.tile_len = int(hp['tile_len'])     # frames per tile of the sequence computation
        model.extra_set = xs
        return model
    net = MLP(in_dim, OUT_DIM[name], hp['hidden'], hp['depth'])
    if name == 'A':
        model = DirectModel('A', net, extra_inputs=xs != 'none')
    elif name == 'D':
        model = DirectModel('D', net, extra_inputs=xs != 'none')
    elif name == 'B':
        model = HardPINN(net)
        model.extra_inputs = xs != 'none'
    else:
        model = SoftPINN(net, hp['lam'])
        model.extra_inputs = xs != 'none'
    model.extra_set = xs
    return model


def count_params(model):
    """Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def describe(model):
    """One-line description for logs."""
    net = getattr(model, 'net', None)
    if isinstance(net, TCN):
        return (f'{model.model_name}: TCN in {net.in_ch} ch {net.channels} levels {net.levels} '
                f'kernel {net.kernel} window {net.window} receptive field {net.receptive_field} '
                f'input offsets {net.offsets} (halo {net.halo}); {count_params(model)} parameters')
    if isinstance(net, MLP):
        return (f'{model.model_name}: MLP {net.in_dim} -> {net.depth} x {net.hidden} -> '
                f'{net.out_dim}; {count_params(model)} parameters')
    return f'{getattr(model, "model_name", type(model).__name__)}: {count_params(model)} parameters'
