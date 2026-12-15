"""Train & evaluate zero-regex SpecTailRefiner on frozen 120-ep VerbalTS drafts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from plugin.spec_tail_refiner import SpecTailRefiner
from plugin.stft_utils import stft_1d
from synthex.eval_models import tokenize_text
from train_plugin import build_time_event_mask, compute_bin_std
from train_verbalts_host import SynthEXVerbalTS

DATA = ROOT / "data" / "synth-ex"
HOST_CKPT = ROOT / "outputs" / "verbalts_host" / "best.pt"
HOST_OUT = ROOT / "outputs" / "verbalts_host"
OUT = ROOT / "outputs" / "spec_tail_refiner"


@torch.no_grad()
def sample_train_drafts(host: SynthEXVerbalTS, caps: list[str], vocab: dict[str, int], n_train: int, device: torch.device) -> np.ndarray:
    cache_path = OUT / f"train_drafts_{n_train}.npy"
    if cache_path.is_file():
        return np.load(cache_path)
    ids, mask, _ = tokenize_text(caps[:n_train], vocab=vocab)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    gens = []
    for i in range(0, n_train, 256):
        ib = torch.from_numpy(ids[i : i + 256]).to(device)
        mb = torch.from_numpy(mask[i : i + 256]).to(device)
        tp = tp_single.unsqueeze(0).expand(ib.shape[0], -1)
        out = host.sample_ddim((ib.shape[0], 1, 128), tp, ib, mb)
        gens.append(out[:, 0, :].cpu().numpy())
    arr = np.concatenate(gens, axis=0).astype(np.float32)
    np.save(cache_path, arr)
    return arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    vocab = hckpt["vocab"]
    host = SynthEXVerbalTS(hckpt["diff_cfg"], hckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(hckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.load(DATA / "train_ts.npy")[: args.n_train, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)[: args.n_train]]
    tr_meta_raw = np.load(DATA / "train_meta_gt.npz")
    tr_meta = {k: tr_meta_raw[k][: args.n_train] for k in tr_meta_raw.files}
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)

    print(f"Sampling {args.n_train} host drafts for SpecTailRefiner training...", flush=True)
    tr_drafts = sample_train_drafts(host, tr_caps, vocab, args.n_train, device)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    refiner = SpecTailRefiner(vocab_size=len(vocab), bin_std=bin_std, d_model=64, n_basis=16).to(device)
    print(f"SpecTailRefiner params: {sum(p.numel() for p in refiner.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    idx_all = torch.arange(args.n_train, dtype=torch.long)
    loader = DataLoader(TensorDataset(torch.from_numpy(tr_drafts), idx_all), batch_size=args.batch_size, shuffle=True)

    for ep in range(1, args.epochs + 1):
        refiner.train()
        losses_log = []
        for xh_b, idx_b in loader:
            xh_b = xh_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            ib = torch.from_numpy(tr_ids[idx_np]).to(device)
            mb = torch.from_numpy(tr_mask[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)

            # Weight extreme samples 3x in event region
            is_ext = torch.from_numpy(np.any(tr_meta["ev_regime"][idx_np] == 2, axis=1).astype(np.float32)).to(device).view(-1, 1)
            ev_w = 1.0 + 2.0 * is_ext

            out = refiner(xh_b, ib, mb)
            x_out = out["x_out"]
            Y = out["Y"]

            # 1) Event waveform + slope L1
            l_wav = (ev_w * m_time * (x_out - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            dx_out = x_out[:, 1:] - x_out[:, :-1]
            dx_gt = x0_gt[:, 1:] - x0_gt[:, :-1]
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (ev_w * m_diff * (dx_out - dx_gt).abs()).sum() / m_diff.sum().clamp_min(1.0)

            # 2) Peak prominence matching on event segments
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ev = (m_time.sum(dim=1) > 0).float()
            pred_pk = ((x_out - b_gt_t).abs() * m_time).amax(dim=1)
            gt_pk = ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)
            l_peak = (has_ev * ev_w.squeeze(1) * (pred_pk - gt_pk).abs()).sum() / has_ev.sum().clamp_min(1.0)

            # 3) Spectral L1 + STFT consistency
            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            l_spec = (Y_ev.real - S_gt_ev.real).abs().mean() + (Y_ev.imag - S_gt_ev.imag).abs().mean()
            S_rt = stft_1d(x_out)
            l_consist = F.mse_loss(S_rt.real, Y.real) + F.mse_loss(S_rt.imag, Y.imag)

            # 4) Background preservation + gate sparsity on non-event areas
            bg_mask = 1.0 - m_time
            l_bg = (bg_mask * (x_out - xh_b) ** 2).sum() / bg_mask.sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_diff + 0.4 * l_peak + 0.5 * l_spec + 0.1 * l_consist + 0.8 * l_bg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            opt.step()
            losses_log.append(float(loss.detach()))

        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[SpecTailRefiner] epoch {ep:02d}/{args.epochs} loss={np.mean(losses_log):.4f}", flush=True)

    torch.save({"refiner": refiner.state_dict(), "bin_std": bin_std}, OUT / "refiner.pt")

    # Single-shot post-hoc refinement on existing VerbalTS host outputs!
    refiner.eval()
    with torch.no_grad():
        for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
            x_host = np.load(HOST_OUT / f"gen_{sp}.npy").astype(np.float32)
            caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
            meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
            ids, mask, _ = tokenize_text(caps, vocab=vocab)
            outs = []
            for i in range(0, len(caps), 256):
                xb = torch.from_numpy(x_host[i : i + 256]).to(device)
                ib = torch.from_numpy(ids[i : i + 256]).to(device)
                mb = torch.from_numpy(mask[i : i + 256]).to(device)
                outs.append(refiner(xb, ib, mb)["x_out"].cpu().numpy())
            gen = np.concatenate(outs, axis=0).astype(np.float32)
            np.save(OUT / f"gen_{sp}.npy", gen)
            d = eval_cttp_and_jftsd(gen, caps, device)
            a = eval_accr(gen, meta, device)
            print(
                f"SpecTailRefiner | {sp:14s} | CTTP={d['CTTP']:.2f} JFTSD={d['J-FTSD']:.3f} "
                f"ACCR={a['ACCR-All']:.3f} Seg={a['ACCR-Seg']:.3f} "
                f"Ext={a['Extreme-Hit']:.3f} Sub={a['Sub-Compliance']:.3f} "
                f"Dbl={a['Double-Peak-Recall']:.3f} FTR={a['False-Trigger-Rate']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
