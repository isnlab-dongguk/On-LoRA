"""On-LoRA module: a shared basis of M rank-R LoRA experts per adapted layer, combined by a prompt-conditioned
router (top-k, renormalised softmax).

  z_x       prompt representation: hidden state after decoder layer round(ZX_DEPTH * n_layers), mean-pooled over
            the prompt tokens and layer-normed (computed once per prompt, no gradient)
  routing   per adapted module: a = W_r z_x + b_r (linear router), keep the top-k of softmax(a), renormalise
  update    delta(x) = SCALING * sum_{e in top-k} g_e B_e A_e x        (q_proj and v_proj of every layer)

Training (train/train_onlora.py) uses the forward below on all M experts with the non-selected ones zeroed, so the
router receives gradient through the kept weights. Serving (build() below, used by eval/eval.py) uses the merged
form: once per request the top-k experts of every module are folded into one rank k*R LoRA
    A' = [A_e1 ; A_e2],  B' = SCALING * [g1 B_e1 , g2 B_e2]   ->   B'A'x = SCALING * sum_e g_e B_e A_e x
and decoding computes base(x) + B'(A'x) only (identical output, no per-token routing).

Hyper-parameters (environment variables; defaults = the paper's configuration):
  M (8)  R (8)  TOPK (2)  RHO (0.1, expert masking prob. during training)  LAM_BAL (0.01)  LAM_DIV (0.01)
  SCALING (2.0)  ZX_DEPTH (0.85)
A checkpoint stores cfg_str(); loading it with a different configuration is refused.
"""
import contextlib
import os

import torch
import torch.nn as nn

from methods import Method


def _f(k, d): return float(os.environ.get(k, d))
def _i(k, d): return int(os.environ.get(k, d))


M = _i("M", 8)
R = _i("R", 8)
TOPK = _i("TOPK", 2)
RHO = _f("RHO", 0.1)
LAM_BAL = _f("LAM_BAL", 0.01)
LAM_DIV = _f("LAM_DIV", 0.01)
SCALING = _f("SCALING", 2.0)
ZX_DEPTH = _f("ZX_DEPTH", 0.85)
TARGETS = ("q_proj", "v_proj")


def cfg_str():
    """Configuration string stored in checkpoints (a loader must build the same configuration)."""
    return (f"M{M} R{R} k{TOPK} rho{RHO} rhor0.0 poolmean projqv layersall divab "
            f"zx{ZX_DEPTH} routeprompt")


class Ctrl:
    """State shared by all adapted modules: the current prompt representation and routing switches."""
    def __init__(self, d):
        self.d = d
        self.z_x = None          # [batch, d] prompt representation; None = adapter off (base output)
        self.k = TOPK
        self.rho = RHO
        self.collect = False     # training: collect mean routing probabilities for the balance loss
        self.balance = []
        self.merged = False      # serving: use the per-request merged LoRA (Ac, Bc)


class OnLoRALinear(nn.Module):
    def __init__(self, base, ctrl):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        din, dout = base.in_features, base.out_features
        self.ctrl = ctrl
        self.A = nn.Parameter(torch.randn(M, R, din) * (1.0 / din ** 0.5))
        self.B = nn.Parameter(torch.zeros(M, dout, R))
        self.router = nn.Linear(ctrl.d, M)
        nn.init.zeros_(self.router.bias)
        self.Ac = self.Bc = None   # merged rank k*R LoRA of the current request (serving)

    def forward(self, h):
        out = self.base(h)
        z = self.ctrl.z_x
        if z is None:
            return out
        if self.ctrl.merged:                             # serving: base + B'(A'x)
            return out + nn.functional.linear(nn.functional.linear(h, self.Ac), self.Bc)
        a = self.router(z.float())                       # [b, M]
        pi = torch.softmax(a, -1)
        if self.ctrl.collect:
            self.ctrl.balance.append(pi.mean(0))
        topi = pi.topk(self.ctrl.k, -1).indices
        msk = torch.full_like(a, float("-inf")); msk.scatter_(-1, topi, 0.0)
        pit = torch.softmax(a + msk, -1)                 # [b, M] renormalised over the top-k
        if self.training and self.ctrl.rho > 0:          # masked subspace training: drop experts with prob. rho
            g = (torch.rand(M, device=h.device) > self.ctrl.rho).float() / (1 - self.ctrl.rho)
            pit = pit * g[None, :]
        A = self.A.to(h.dtype); B = self.B.to(h.dtype)
        xa = torch.einsum("bsd,mrd->bsmr", h, A)
        xb = torch.einsum("bsmr,mor->bsmo", xa, B)
        w = pit.to(h.dtype)[:, None, :, None]
        return out + (xb * w).sum(2) * SCALING

    def div_loss(self):
        """Diversity loss: squared overlap between different experts' A and B subspaces."""
        A, B = self.A.float(), self.B.float()
        eye = torch.eye(M, device=A.device).bool()
        GA = torch.einsum("iad,jbd->ijab", A, A)
        la = (GA ** 2).sum((2, 3)).masked_fill(eye, 0).sum()
        GB = torch.einsum("ioa,job->ijab", B, B)
        lb = (GB ** 2).sum((2, 3)).masked_fill(eye, 0).sum()
        return la + lb


def build_modules(model, ctrl):
    """Wrap q_proj / v_proj of every decoder layer; returns the wrapped modules in model order."""
    mods = []
    for layer in model.model.layers:
        attn = layer.self_attn
        for nm in TARGETS:
            if hasattr(attn, nm):
                setattr(attn, nm, OnLoRALinear(getattr(attn, nm), ctrl)); mods.append(getattr(attn, nm))
    return mods


def zx_layer(n_layers):
    return 0 if ZX_DEPTH <= 0 else min(n_layers - 1, round(ZX_DEPTH * n_layers))


class _Stop(Exception):
    pass


class ZxEncoder:
    """Computes z_x with the adapter off: runs the backbone up to decoder layer zx_layer (then stops),
    mean-pools the hidden states over `pool_mask` and layer-norms them."""
    def __init__(self, model, ctrl):
        self.model, self.ctrl = model, ctrl
        self.layer = zx_layer(model.config.num_hidden_layers)
        self._cap = {}
        if self.layer > 0:
            model.model.layers[self.layer].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self._cap.get("on"):
            self._cap["h"] = out[0] if isinstance(out, tuple) else out
            raise _Stop

    @torch.no_grad()
    def __call__(self, input_ids, attention_mask, pool_mask):
        if self.layer == 0:
            e = self.model.get_input_embeddings()(input_ids)
        else:
            saved, self.ctrl.z_x = self.ctrl.z_x, None
            self._cap["on"] = True
            try:
                self.model(input_ids=input_ids, attention_mask=attention_mask)
            except _Stop:
                pass
            finally:
                self._cap["on"] = False
                self.ctrl.z_x = saved
            e = self._cap["h"]
        m = pool_mask.unsqueeze(-1).to(e.dtype)
        z = (e * m).sum(1) / m.sum(1).clamp(min=1)
        return nn.functional.layer_norm(z.float(), (z.shape[-1],))


class Merger:
    """Serving: fold every module's top-k experts into one rank k*R LoRA for the current z_x (batch 1).
    Modules of the same shape are processed together (stacked routers / experts; the expert weights are
    re-viewed into the stack, not copied)."""
    def __init__(self, mods, ctrl):
        self.ctrl = ctrl
        groups = {}
        for mm in mods:
            groups.setdefault((mm.base.in_features, mm.base.out_features), []).append(mm)
        self.G = []
        for gm in groups.values():
            As = torch.stack([mm.A.data for mm in gm]); Bs = torch.stack([mm.B.data for mm in gm])
            Wr = torch.stack([mm.router.weight.data for mm in gm]); br = torch.stack([mm.router.bias.data for mm in gm])
            for i, mm in enumerate(gm):
                mm.A.data, mm.B.data, mm.router.weight.data, mm.router.bias.data = As[i], Bs[i], Wr[i], br[i]
            gi = torch.arange(len(gm), device=As.device)[:, None]
            self.G.append((gm, As, Bs, Wr, br, gi))
        ctrl.merged = True

    @torch.no_grad()
    def __call__(self):
        z = self.ctrl.z_x.float()
        assert z.shape[0] == 1, "merged serving is batch 1"
        k = self.ctrl.k
        for gm, As, Bs, Wr, br, gi in self.G:
            a = torch.einsum("gmd,d->gm", Wr, z[0]) + br                  # = router(z) per module
            top = a.topk(k, -1).indices                                   # [G, k]
            w = torch.softmax(a.gather(-1, top), -1)                      # renormalised over the top-k
            g, R_, din = len(gm), As.shape[2], As.shape[3]
            Ac = As[gi, top].reshape(g, k * R_, din)                      # [G, kR, din]
            Bc = (Bs[gi, top] * (w * SCALING).to(Bs.dtype)[:, :, None, None]
                  ).permute(0, 2, 1, 3).reshape(g, -1, k * R_)            # [G, dout, kR]
            for i, mm in enumerate(gm):
                mm.Ac, mm.Bc = Ac[i], Bc[i]


def ckpt_path(short, seed):
    """Trained On-LoRA state of one (backbone, seed); ONLORA_CKPT overrides the file."""
    from utils.common import CKPT_DIR
    return os.environ.get("ONLORA_CKPT") or os.path.join(CKPT_DIR, short, f"onlora_seed{seed}.pt")


def ckpt_state(mods):
    """Trainable state only (experts A/B + router of every adapted module); the frozen backbone is not saved."""
    return {f"{i}.{k}": v.detach().float().cpu() for i, mm in enumerate(mods)
            for k, v in mm.state_dict().items() if not k.startswith("base.")}


def ckpt_load(mods, sd):
    """Write a saved state into freshly built modules (same configuration); keeps each tensor's dtype/device."""
    with torch.no_grad():
        for i, mm in enumerate(mods):
            for k, v in mm.state_dict().items():
                if not k.startswith("base."):
                    v.copy_(sd[f"{i}.{k}"].to(v.device, v.dtype))


def build(base, dev, short, seed):
    """Serving: the trained On-LoRA state on `base` with merged serving. Per request (prep_req, timed as setup):
    z_x -> routing -> the top-k experts of every module folded into one rank k*R LoRA; decoding = base + B'(A'x).
    Resident beyond the backbone: experts (bf16, as task adapters) + routers (fp32); no adapter bank."""
    path = ckpt_path(short, seed)
    assert os.path.exists(path), f"no On-LoRA checkpoint {path}; train it first: SEED={seed} python train/train_onlora.py {short}"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["cfg"] == cfg_str(), f"checkpoint config {ck['cfg']!r} != {cfg_str()!r} (set the same M, R, TOPK, ...)"
    ctrl = Ctrl(base.config.hidden_size)
    mods = build_modules(base, ctrl)
    for mm in mods: mm.to(dev)
    ckpt_load(mods, ck["state"])
    for mm in mods:
        mm.A.data = mm.A.data.bfloat16(); mm.B.data = mm.B.data.bfloat16(); mm.eval()
    zx = ZxEncoder(base, ctrl)
    merge = Merger(mods, ctrl)

    class OnLoRA(Method):
        def prep_req(self, p, enc, t):
            ctrl.z_x = None
            ctrl.z_x = zx(enc["input_ids"], enc["attention_mask"], enc["attention_mask"])
            merge()

        @contextlib.contextmanager
        def adapter_off(self):
            """No z_x: every wrapped layer returns its base output."""
            saved, ctrl.z_x = ctrl.z_x, None
            try: yield
            finally: ctrl.z_x = saved

    M = OnLoRA()
    M.model, M.ckpt = base, path
    M.resident = [p for mm in mods for n, p in mm.named_parameters() if not n.startswith("base.")]
    return M
