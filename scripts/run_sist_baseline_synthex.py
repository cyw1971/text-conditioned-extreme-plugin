"""Fair apples-to-apples SIST baseline (TopK-SAE + 3-seg MLP + Dynamic Top-K Latent Steering)
on the exact same frozen VerbalTS-Qwen3 host and Synth-EX dataset.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from synthex.eval_models import extract_gt_targets  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "verbalts_qwen_host" / "best.pt"
OUT = ROOT / "outputs" / "sist_vs_ours_verbalts"


class TopKSparseAutoencoder(nn.Module):
    """Canonical SIST Top-K SAE (k=48, standardized inputs, normalized decoder)."""

    def __init__(self, input_dim: int, latent_dim: int = 256, topk_k: int = 48):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.topk_k = topk_k
        self.W_enc = nn.Parameter(torch.empty(input_dim, latent_dim))
        self.b_enc = nn.Parameter(torch.zeros(latent_dim))
        self.W_dec = nn.Parameter(torch.empty(latent_dim, input_dim))
        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("mu_h", torch.zeros(input_dim))
        self.register_buffer("sigma_h", torch.ones(input_dim))
        nn.init.kaiming_uniform_(self.W_enc, nonlinearity="relu")
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.t())
            self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-6))

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        hn = (h - self.mu_h) / self.sigma_h.clamp_min(1e-6)
        pre = hn @ self.W_enc + self.b_enc
        act = F.relu(pre)
        vals, idx = torch.topk(act, k=self.topk_k, dim=-1)
        z = torch.zeros_like(act)
        z.scatter_(-1, idx, vals)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        hn = z @ self.W_dec + self.b_dec
        return hn * self.sigma_h.clamp_min(1e-6) + self.mu_h

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(h)
        h_rec = self.decode(z)
        return h_rec, z


class SegLatentClassifier(nn.Module):
    """3-segment MLP classifier over mean-pooled SAE latents (B, 3, D_lat)."""

    def __init__(self, latent_dim: int = 256, hidden: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.topo_head = nn.Linear(hidden, 9)
        self.reg_head = nn.Linear(hidden, 3)

    def forward(self, z_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z_seq: (B, L, D_lat) -> segment mean pools (B, 3, D_lat)
        L = z_seq.shape[1]
        b0, b1 = L // 3, (2 * L) // 3
        segs = torch.stack([z_seq[:, :b0].mean(1), z_seq[:, b0:b1].mean(1), z_seq[:, b1:].mean(1)], dim=1)
        h = self.trunk(segs)
        return self.topo_head(h), self.reg_head(h)


def _extract_res_tensor(out):
    # VerbalTS ResidualBlock returns (x + residual, skip); skip drives the final noise head!
    return out[1] if isinstance(out, tuple) and len(out) >= 2 else (out[0] if isinstance(out, tuple) else out)


def _replace_res_tensor(orig_out, new_t):
    if isinstance(orig_out, tuple) and len(orig_out) >= 2:
        return (orig_out[0], new_t) + orig_out[2:]
    if isinstance(orig_out, tuple):
        return (new_t,) + orig_out[1:]
    return new_t


@torch.no_grad()
def collect_activations(host: SynthEXVerbalTSQwen, x0: np.ndarray, qf: torch.Tensor, qm: torch.Tensor, device: torch.device, max_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect residual_layers[2] activations over t in [5, 45]."""
    ddpm = host.generator.ddpm
    layer = host.generator.diff_model.residual_layers[2]
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    buf = []

    def hook(_m, _inp, out):
        t = _extract_res_tensor(out)  # (B, C, 1, L) or (B, C, L)
        if t.ndim == 4:
            t = t[:, :, 0, :]
        buf.append(t.permute(0, 2, 1).detach().cpu())  # (B, L, C)

    handle = layer.register_forward_hook(hook)
    idx_list = []
    for i in range(0, min(len(x0), max_n), 256):
        xb = torch.from_numpy(x0[i : i + 256]).to(device)
        fb = qf[i : i + 256].to(device)
        mb = qm[i : i + 256].to(device)
        B = xb.shape[0]
        t = torch.randint(5, 46, (B,), device=device, dtype=torch.long)
        xt = ddpm.forward(xb, t, torch.randn_like(xb))
        tokens, pad = host.attr_en(fb, mb)
        attr_emb = host.cond_projector(tokens, t, pad)
        tp = tp_single.unsqueeze(0).expand(B, -1)
        _ = host.generator.predict_noise(xt, tp, attr_emb, t)
        idx_list.append(torch.arange(i, i + B, dtype=torch.long))
    handle.remove()
    return torch.cat(buf, dim=0), torch.cat(idx_list, dim=0)


def sample_with_sist(
    host: SynthEXVerbalTSQwen,
    sae: TopKSparseAutoencoder,
    clf: SegLatentClassifier,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    meta: dict,
    eta: float,
    steer_k: int,
    max_step: float,
    device: torch.device,
    seed: int = 0,
) -> np.ndarray:
    """DDIM sampling with SIST Dynamic Top-K SAE Latent Classifier Guidance over t in [5, 45]."""
    torch.manual_seed(seed)
    host.eval()
    sae.eval()
    clf.eval()
    gt = extract_gt_targets(meta)
    tgt_topo_all = torch.from_numpy(gt["seg_topo"])
    tgt_reg_all = torch.from_numpy(gt["seg_reg"])
    layer = host.generator.diff_model.residual_layers[2]
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    gens = []
    for i in range(0, len(qf_all), 128):
        fb = qf_all[i : i + 128].to(device)
        mb = qm_all[i : i + 128].to(device)
        tt = tgt_topo_all[i : i + 128].to(device)
        tr = tgt_reg_all[i : i + 128].to(device)
        B = fb.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        with torch.no_grad():
            tokens, pad = host.attr_en(fb, mb)
            x = torch.randn((B, 1, 128), device=device)

        for step in range(host.generator.num_steps - 1, -1, -1):
            t = torch.full((B,), step, device=device, dtype=torch.long)
            in_win = (5 <= step <= 45) and (eta > 0.0)

            def steer_hook(_m, _inp, out):
                orig_t = _extract_res_tensor(out)
                is_4d = (orig_t.ndim == 4)
                h = orig_t[:, :, 0, :] if is_4d else orig_t  # (B, C, L)
                h_seq = h.permute(0, 2, 1)  # (B, L, C)
                with torch.enable_grad():
                    z = sae.encode(h_seq.detach()).detach().requires_grad_(True)
                    h_rec_0 = sae.decode(z.detach())
                    topo_l, reg_l = clf(z)
                    lp_topo = F.log_softmax(topo_l, dim=-1).gather(-1, tt.unsqueeze(-1)).squeeze(-1).sum()
                    lp_reg = F.log_softmax(reg_l, dim=-1).gather(-1, tr.unsqueeze(-1)).squeeze(-1).sum()
                    obj = lp_topo + lp_reg
                    grad = torch.autograd.grad(obj, z)[0]
                    # Dynamic Top-K per token by gradient magnitude
                    g_abs = grad.abs()
                    _, idx = torch.topk(g_abs, k=min(steer_k, z.shape[-1]), dim=-1)
                    mask = torch.zeros_like(grad)
                    mask.scatter_(-1, idx, 1.0)
                    delta = (eta * grad * mask).clamp(-max_step, max_step)
                    z_new = (z.detach() + delta).clamp_min(0.0)
                    h_rec_1 = sae.decode(z_new)
                    h_new_seq = h_seq.detach() + (h_rec_1 - h_rec_0).detach()
                h_new = h_new_seq.permute(0, 2, 1)
                if is_4d:
                    h_new = h_new.unsqueeze(2)
                return _replace_res_tensor(out, h_new)

            handle = layer.register_forward_hook(steer_hook) if in_win else None
            with torch.no_grad():
                noise = torch.randn_like(x)
                attr_emb = host.cond_projector(tokens, t, pad)
                pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
                x = host.generator.ddim.reverse(x, pred_noise, t, noise, is_determin=True)
            if handle is not None:
                handle.remove()

        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.transpose(np.load(DATA / "train_ts.npy").astype(np.float32), (0, 2, 1))
    va_x = np.transpose(np.load(DATA / "val_ts.npy").astype(np.float32), (0, 2, 1))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    q_va = torch.load(QWEN_CACHE / "val.pt", map_location="cpu", weights_only=False)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    va_meta = dict(np.load(DATA / "val_meta_gt.npz"))

    print("Collecting VerbalTS-Qwen3 residual_layers[2] activations...", flush=True)
    tr_h, tr_idx = collect_activations(host, tr_x, q_tr["feats"], q_tr["masks"], device, max_n=8000)
    va_h, va_idx = collect_activations(host, va_x, q_va["feats"], q_va["masks"], device, max_n=1000)
    C = tr_h.shape[-1]
    print(f"Collected tr_h={tr_h.shape}, va_h={va_h.shape}", flush=True)

    # 1. Train TopK-SAE
    sae = TopKSparseAutoencoder(input_dim=C, latent_dim=256, topk_k=48).to(device)
    with torch.no_grad():
        flat_tr = tr_h.reshape(-1, C)
        sae.mu_h.copy_(flat_tr.mean(0).to(device))
        sae.sigma_h.copy_(flat_tr.std(0).clamp_min(1e-4).to(device))

    opt_s = torch.optim.AdamW(sae.parameters(), lr=1e-3)
    sae_loader = DataLoader(TensorDataset(tr_h), batch_size=256, shuffle=True)
    for ep in range(1, 16):
        sae.train()
        ls = []
        for (hb,) in sae_loader:
            hb = hb.to(device)
            hr, _ = sae(hb)
            loss = F.mse_loss(hr, hb)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            with torch.no_grad():
                sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            ls.append(float(loss.detach()))
        if ep % 5 == 0 or ep == 1:
            print(f"[SIST-SAE] epoch {ep:02d}/15 recon_mse={np.mean(ls):.5f}", flush=True)
    sae.eval()

    # Encode latents for classifier training
    with torch.no_grad():
        z_tr = torch.cat([sae.encode(tr_h[i : i + 256].to(device)).cpu() for i in range(0, len(tr_h), 256)], dim=0)
        z_va = torch.cat([sae.encode(va_h[i : i + 256].to(device)).cpu() for i in range(0, len(va_h), 256)], dim=0)

    tr_gt = extract_gt_targets({k: v[tr_idx.numpy()] for k, v in tr_meta.items()})
    va_gt = extract_gt_targets({k: v[va_idx.numpy()] for k, v in va_meta.items()})

    # 2. Train 3-segment latent MLP classifier
    clf = SegLatentClassifier(latent_dim=256, hidden=128).to(device)
    opt_c = torch.optim.AdamW(clf.parameters(), lr=2e-3, weight_decay=1e-4)
    c_loader = DataLoader(TensorDataset(z_tr, torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True)
    best_va_acc = 0.0
    for ep in range(1, 21):
        clf.train()
        for zb, tb, rb in c_loader:
            zb, tb, rb = zb.to(device), tb.to(device), rb.to(device)
            tl, rl = clf(zb)
            loss = F.cross_entropy(tl.view(-1, 9), tb.view(-1)) + F.cross_entropy(rl.view(-1, 3), rb.view(-1))
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            opt_c.step()
        clf.eval()
        with torch.no_grad():
            tl, rl = clf(z_va.to(device))
            ta = float((tl.argmax(-1).cpu().numpy() == va_gt["seg_topo"]).mean())
            ra = float((rl.argmax(-1).cpu().numpy() == va_gt["seg_reg"]).mean())
            if 0.5 * (ta + ra) > best_va_acc:
                best_va_acc = 0.5 * (ta + ra)
                torch.save(clf.state_dict(), OUT / "sist_clf.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"[SIST-CLF] epoch {ep:02d}/20 val_topo={ta:.4f} val_reg={ra:.4f}", flush=True)
    clf.load_state_dict(torch.load(OUT / "sist_clf.pt", map_location=device, weights_only=False))
    clf.eval()

    # 3. SIST val calibration (512 samples, seed=42, Joint ACCR+CTTP)
    va_caps_all = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    idx_v = np.random.default_rng(2026).permutation(len(va_caps_all))[:512]
    va_caps_s = [va_caps_all[i] for i in idx_v]
    va_meta_s = {k: v[idx_v] for k, v in va_meta.items()}
    qf_vs, qm_vs = q_va["feats"][idx_v], q_va["masks"][idx_v]

    val_grid = []
    for eta, mstep in [(5.0, 0.5), (20.0, 2.0), (80.0, 5.0), (320.0, 10.0)]:
        gen = sample_with_sist(host, sae, clf, qf_vs, qm_vs, va_meta_s, eta=eta, steer_k=32, max_step=mstep, device=device, seed=42)
        dist = eval_cttp_and_jftsd(gen, va_caps_s, device)
        accr = eval_accr(gen, va_meta_s, device)
        joint = 0.5 * accr["ACCR-All"] + 0.5 * (dist["CTTP"] / 100.0)
        row = {"eta": eta, "max_step": mstep, "joint": joint, **dist, **accr}
        val_grid.append(row)
        print(f"[SIST-val] eta={eta:5.1f} max_step={mstep:4.1f} | CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} joint={joint:.4f}", flush=True)

    champ = max(val_grid, key=lambda r: r["joint"])
    print(f"\n[SIST-CHAMP] eta={champ['eta']} max_step={champ['max_step']} (joint={champ['joint']:.4f})", flush=True)

    # 4. Evaluate SIST champion on test_id and test_extreme
    test_res = {}
    for sp in ("test_id", "test_extreme"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gen = sample_with_sist(host, sae, clf, q_sp["feats"], q_sp["masks"], meta, eta=champ["eta"], steer_k=32, max_step=champ["max_step"], device=device, seed=0)
        np.save(OUT / f"gen_sist_{sp}.npy", gen)
        dist = eval_cttp_and_jftsd(gen, caps, device)
        accr = eval_accr(gen, meta, device)
        test_res[sp] = {**dist, **accr}
        print(f"[SIST-TEST][{sp}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} FID={dist['FID']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} Dbl={accr['Double-Peak-Recall']:.4f} FTR={accr['False-Trigger-Rate']:.4f}", flush=True)

    (OUT / "sist_results.json").write_text(
        json.dumps({"val_grid": val_grid, "champion": champ, "test_results": test_res}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
