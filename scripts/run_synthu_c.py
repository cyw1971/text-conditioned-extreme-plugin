"""Scheme C1 on synth-u with VerbalTS paper training settings.

C1: time-domain diffusion; STFT per-cell affine + dual-branch predicts time noise.
Training / eval knobs follow ConTSG VerbalTS synth-u configs:
700 epochs, effective batch 256, lr 1e-3, cosine, weight decay 1e-4,
quad beta 1e-4→0.5 over 50 steps, early stopping patience 50,
DDIM draws per caption (default 1; use --n-samples 10 for VerbalTS protocol), no z-score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ours.stft_space import STFTConfig, STFTSpaceDenoiser, istft_coeff, make_window, stft_coeff

DATA_CANDIDATES = [
    Path(r"C:\Users\Chuya\Desktop\ts-sae-control\vendor\Verbalts_SAE\datasets\synth-u"),
    Path(r"C:\Users\Chuya\Desktop\ts-sae-control\vendor\Verbalts_SAE_baseline\datasets\synth-u"),
    Path(r"C:\Users\Chuya\Desktop\ts-sae-control\data\hf\ConTSG-Bench-Datasets\synth-u"),
    Path(r"C:\Users\Chuya\Desktop\数据集ts-sae\01_synth-u"),
]
OUT = ROOT / "outputs" / "synthu_c"
QWEN = Path(
    r"C:\Users\Chuya\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B"
    r"\snapshots\97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
)
SEED = 0
EPOCHS = 700
EFFECTIVE_BATCH = 256
MICRO_BATCH = 32
ACCUM = EFFECTIVE_BATCH // MICRO_BATCH
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 50
D_MODEL = 64
N_LAYERS = 3
N_HEADS = 8
N_STEPS = 50
LENGTH = 128
N_FFT = 32
HOP = 4
N_SAMPLES = 10  # match ConTSG VerbalTS eval.n_samples
BETA_START = 1e-4
BETA_END = 0.5
GRAD_CLIP = 1.0
BEST_PATH = OUT / "best.pt"
LAST_PATH = OUT / "last.pt"
HISTORY_PATH = OUT / "history.json"
PAUSE_FLAG = OUT / "PAUSE"


def resolve_data() -> Path:
    for path in DATA_CANDIDATES:
        if (path / "train_ts.npy").is_file() and (path / "train_text_caps.npy").is_file():
            return path
    raise SystemExit("synth-u data not found in DATA_CANDIDATES")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_series(path: Path) -> torch.Tensor:
    array = np.load(path).astype(np.float32)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return torch.from_numpy(array)


def load_captions(path: Path) -> list[str]:
    return [str(item) for item in np.load(path, allow_pickle=True).reshape(-1)]


def make_schedule(n_steps: int, device: torch.device) -> torch.Tensor:
    """VerbalTS / CSDI quadratic schedule: linspace(sqrt(start), sqrt(end))^2."""
    beta = torch.linspace(BETA_START**0.5, BETA_END**0.5, n_steps, device=device).pow(2)
    return torch.cumprod(1.0 - beta, dim=0)


def q_sample(x0: torch.Tensor, t: torch.Tensor, alpha_bar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ab = alpha_bar[t][:, None]
    eps = torch.randn_like(x0)
    return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps, eps


def batch_iter(n: int, batch: int, device: torch.device):
    order = torch.randperm(n, device=device)
    for start in range(0, n, batch):
        yield order[start : start + batch]


@torch.no_grad()
def noise_on_split(
    model: STFTSpaceDenoiser,
    series: torch.Tensor,
    captions: list[str],
    alpha_bar: torch.Tensor,
    batch: int,
) -> float:
    model.eval()
    totals = []
    for start in range(0, series.shape[0], batch):
        idx = slice(start, start + batch)
        batch_caps = captions[start : start + batch]
        t = torch.randint(0, alpha_bar.shape[0], (series[idx].shape[0],), device=series.device)
        x_t, eps = q_sample(series[idx], t, alpha_bar)
        _, parts = model.losses(x_t, eps, t, batch_caps)
        totals.append(parts["noise"])
    model.train()
    return float(np.mean(totals)) if totals else 0.0


@torch.no_grad()
def sample(model: STFTSpaceDenoiser, captions: list[str], alpha_bar: torch.Tensor, length: int) -> torch.Tensor:
    x = torch.randn(len(captions), length, device=alpha_bar.device)
    for step in reversed(range(alpha_bar.shape[0])):
        t = torch.full((x.shape[0],), step, device=x.device, dtype=torch.long)
        eps = model(x, t, captions)
        ab = alpha_bar[step]
        ab_prev = alpha_bar[step - 1] if step > 0 else torch.ones((), device=x.device)
        x0 = (x - (1.0 - ab).sqrt() * eps) / ab.sqrt().clamp_min(1e-8)
        x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps
    return x


@torch.no_grad()
def sample_split(
    model: STFTSpaceDenoiser,
    captions: list[str],
    alpha_bar: torch.Tensor,
    length: int,
    batch: int,
) -> torch.Tensor:
    pieces = []
    for start in range(0, len(captions), batch):
        pieces.append(sample(model, captions[start : start + batch], alpha_bar, length))
        print(f"sample captions {min(start + batch, len(captions))}/{len(captions)}", flush=True)
    return torch.cat(pieces, dim=0)


def train_config() -> dict:
    return {
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "n_steps": N_STEPS,
        "n_fft": N_FFT,
        "hop": HOP,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
        "schedule": "quad",
    }


def save_ckpt(
    path: Path,
    model: STFTSpaceDenoiser,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.CosineAnnealingLR,
    epoch: int,
    valid_noise: float,
    best_valid: float,
    bad_epochs: int,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "epoch": epoch,
            "valid_noise": valid_noise,
            "best_valid": best_valid,
            "bad_epochs": bad_epochs,
            "config": train_config(),
        },
        path,
    )


def bad_streak(history: list[dict]) -> tuple[float, int]:
    if not history:
        return float("inf"), 0
    best_row = min(history, key=lambda row: float(row["valid_noise"]))
    best_valid = float(best_row["valid_noise"])
    bad = int(history[-1]["epoch"]) - int(best_row["epoch"])
    return best_valid, max(bad, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scheme C on synth-u")
    parser.add_argument("--resume", action="store_true", help="continue from outputs/synthu_c/last.pt or best.pt")
    parser.add_argument("--eval-only", action="store_true", help="load best.pt and sample test only")
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help=f"DDIM draws per caption at eval (default {N_SAMPLES}, VerbalTS uses 10)",
    )
    return parser.parse_args()


@torch.no_grad()
def sample_split_multi(
    model: STFTSpaceDenoiser,
    captions: list[str],
    alpha_bar: torch.Tensor,
    length: int,
    batch: int,
    n_samples: int,
) -> torch.Tensor:
    """Return gen with shape (n_captions * n_samples, length), caption-major order."""
    pieces = []
    for sample_id in range(n_samples):
        print(f"sample round {sample_id + 1}/{n_samples}", flush=True)
        pieces.append(sample_split(model, captions, alpha_bar, length, batch))
    # stack as (N, S, L) then interleave to (N*S, L) caption-major
    stacked = torch.stack(pieces, dim=1)  # (N, S, L)
    return stacked.reshape(-1, length)


def main() -> None:
    args = parse_args()
    n_samples = int(args.n_samples) if args.n_samples is not None else N_SAMPLES
    if n_samples < 1:
        raise SystemExit("--n-samples must be >= 1")
    if EFFECTIVE_BATCH % MICRO_BATCH != 0:
        raise SystemExit(f"EFFECTIVE_BATCH {EFFECTIVE_BATCH} must divide by MICRO_BATCH {MICRO_BATCH}")
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    DATA = resolve_data()
    print(f"data={DATA}", flush=True)
    train_x = load_series(DATA / "train_ts.npy").to(device)
    valid_x = load_series(DATA / "valid_ts.npy").to(device)
    test_x = load_series(DATA / "test_ts.npy").to(device)
    train_caps = load_captions(DATA / "train_text_caps.npy")
    valid_caps = load_captions(DATA / "valid_text_caps.npy")
    test_caps = load_captions(DATA / "test_text_caps.npy")
    cfg = STFTConfig(LENGTH, N_FFT, HOP)
    window = make_window(N_FFT, device, train_x.dtype)
    restored = istft_coeff(stft_coeff(train_x[:1024], window, cfg), window, cfg)
    inverse_rel = float((restored - train_x[:1024]).pow(2).mean().sqrt() / train_x[:1024].pow(2).mean().sqrt())
    print(f"inverse rel rmse {inverse_rel:.4e}", flush=True)
    print(f"stft grid freq={cfg.n_freq} frame={cfg.n_frame} cells={cfg.n_freq * cfg.n_frame}", flush=True)
    print(
        f"verbalts-matched: epochs={EPOCHS} effective_batch={EFFECTIVE_BATCH} "
        f"micro={MICRO_BATCH} accum={ACCUM} lr={LR} quad beta {BETA_START}->{BETA_END} "
        f"steps={N_STEPS} layers={N_LAYERS} heads={N_HEADS} n_samples={n_samples}",
        flush=True,
    )
    alpha_bar = make_schedule(N_STEPS, device)
    model = STFTSpaceDenoiser(str(QWEN), LENGTH, N_FFT, HOP, D_MODEL, N_LAYERS, N_HEADS, N_STEPS).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_valid = float("inf")
    bad_epochs = 0
    start_epoch = 0
    history: list[dict] = []

    if args.resume or args.eval_only:
        ckpt_path = LAST_PATH if LAST_PATH.exists() and not args.eval_only else BEST_PATH
        if not ckpt_path.exists():
            ckpt_path = BEST_PATH
        if not ckpt_path.exists():
            raise SystemExit(f"no checkpoint at {LAST_PATH} or {BEST_PATH}")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
        if missing or unexpected:
            print(f"checkpoint mismatch missing={list(missing)[:8]} unexpected={list(unexpected)[:8]}", flush=True)
        if "optimizer" in checkpoint and not args.eval_only:
            opt.load_state_dict(checkpoint["optimizer"])
            if "scheduler" in checkpoint:
                sched.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"])
            best_valid = float(checkpoint.get("best_valid", checkpoint.get("valid_noise", float("inf"))))
            bad_epochs = int(checkpoint.get("bad_epochs", 0))
            print(f"resumed full state from {ckpt_path} epoch {start_epoch}", flush=True)
        else:
            # weights-only resume (today's pause): rebuild schedule + early-stop from history
            if HISTORY_PATH.exists():
                history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                start_epoch = int(history[-1]["epoch"]) if history else int(checkpoint["epoch"])
                best_valid, bad_epochs = bad_streak(history)
            else:
                start_epoch = int(checkpoint["epoch"])
                best_valid = float(checkpoint.get("valid_noise", float("inf")))
                bad_epochs = 0
            for _ in range(start_epoch):
                sched.step()
            print(
                f"resumed weights from {ckpt_path}; start after epoch {start_epoch}; "
                f"best_valid {best_valid:.4f} bad {bad_epochs}/{PATIENCE}",
                flush=True,
            )

    if args.eval_only:
        model.eval()
        gen = sample_split_multi(model, test_caps, alpha_bar, LENGTH, MICRO_BATCH, n_samples)
        arr = gen.detach().cpu().numpy()
        np.save(OUT / "gen_test.npy", arr)
        meta = {
            "n_samples_per_caption": n_samples,
            "n_captions": len(test_caps),
            "shape": list(arr.shape),
            "layout": "caption-major: flatten(N, S, L) -> (N*S, L)",
            "checkpoint": str(BEST_PATH if BEST_PATH.exists() else LAST_PATH),
        }
        (OUT / "gen_test_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"wrote gen_test.npy {arr.shape} mean {float(gen.mean()):.4f} std {float(gen.std()):.4f}",
            flush=True,
        )
        return

    if HISTORY_PATH.exists() and args.resume and not history:
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))

    model.train()
    if PAUSE_FLAG.exists():
        PAUSE_FLAG.unlink()
    for epoch in range(start_epoch, EPOCHS):
        totals = []
        opt.zero_grad(set_to_none=True)
        step_in_epoch = 0
        for idx in batch_iter(train_x.shape[0], MICRO_BATCH, device):
            batch_caps = [train_caps[int(item)] for item in idx.tolist()]
            t = torch.randint(0, N_STEPS, (idx.shape[0],), device=device)
            x_t, eps = q_sample(train_x[idx], t, alpha_bar)
            loss, parts = model.losses(x_t, eps, t, batch_caps)
            (loss / ACCUM).backward()
            totals.append(parts)
            step_in_epoch += 1
            if step_in_epoch % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
                opt.step()
                opt.zero_grad(set_to_none=True)
        if step_in_epoch % ACCUM != 0:
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
        train_noise = float(np.mean([item["noise"] for item in totals]))
        valid_noise = noise_on_split(model, valid_x, valid_caps, alpha_bar, MICRO_BATCH)
        sched.step()
        row = {
            "epoch": epoch + 1,
            "train_noise": train_noise,
            "valid_noise": valid_noise,
            "lr": float(opt.param_groups[0]["lr"]),
        }
        history.append(row)
        improved = valid_noise < best_valid - 1e-6
        if improved:
            best_valid = valid_noise
            bad_epochs = 0
            save_ckpt(BEST_PATH, model, opt, sched, epoch + 1, valid_noise, best_valid, bad_epochs)
        else:
            bad_epochs += 1
        save_ckpt(LAST_PATH, model, opt, sched, epoch + 1, valid_noise, best_valid, bad_epochs)
        print(
            f"epoch {epoch + 1:03d} train {train_noise:.4f} valid {valid_noise:.4f} "
            f"best {best_valid:.4f} bad {bad_epochs}/{PATIENCE} lr {row['lr']:.2e}",
            flush=True,
        )
        HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if PAUSE_FLAG.exists():
            print(f"pause requested after epoch {epoch + 1}; last.pt and best.pt kept", flush=True)
            PAUSE_FLAG.unlink(missing_ok=True)
            return
        if bad_epochs >= PATIENCE:
            print(f"early stop at epoch {epoch + 1}", flush=True)
            break

    checkpoint = torch.load(BEST_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    gen = sample_split_multi(model, test_caps, alpha_bar, LENGTH, MICRO_BATCH, n_samples)
    arr = gen.detach().cpu().numpy()
    np.save(OUT / "gen_test.npy", arr)
    (OUT / "gen_test_meta.json").write_text(
        json.dumps(
            {
                "n_samples_per_caption": n_samples,
                "n_captions": len(test_caps),
                "shape": list(arr.shape),
                "layout": "caption-major: flatten(N, S, L) -> (N*S, L)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "dataset": str(DATA),
        "scheme": "C",
        "matched_to": "VerbalTS / ConTSG verbalts_synth-u train + eval.n_samples=10",
        "normalize": "none",
        "backbone": "Qwen per-cell STFT affine, dual-branch real/imag self-attention with interactive FFN, exact istft to noise",
        "stft": {"n_fft": N_FFT, "hop": HOP, "n_freq": cfg.n_freq, "n_frame": cfg.n_frame},
        "diffusion": {
            "steps": N_STEPS,
            "schedule": "quad",
            "beta_start": BETA_START,
            "beta_end": BETA_END,
        },
        "train": {
            "epochs_max": EPOCHS,
            "epochs_ran": len(history),
            "best_epoch": int(checkpoint["epoch"]),
            "best_valid_noise": float(checkpoint.get("valid_noise", checkpoint.get("best_valid", float("nan")))),
            "effective_batch": EFFECTIVE_BATCH,
            "micro_batch": MICRO_BATCH,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "cosine",
            "early_stopping_patience": PATIENCE,
            "gradient_clip": GRAD_CLIP,
            "d_model": D_MODEL,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
        },
        "loss": "noise",
        "inverse_rel_rmse": inverse_rel,
        "n_samples_per_caption": n_samples,
        "gen_mean": float(gen.mean()),
        "gen_std": float(gen.std()),
        "real_std": float(test_x.std()),
        "split": {"train": int(train_x.shape[0]), "valid": int(valid_x.shape[0]), "test": int(test_x.shape[0])},
        "verbalts_paper": {"FID": 28.29, "JFTSD": 32.26, "CTTP": 37.56, "source": "VerbalTS Table 1, Synth-U, text row"},
        "verbalts_contsg_expected": {
            "FID": 38.01059001158677,
            "JFTSD": 41.473615746430596,
            "CTTP": 26.90989910888672,
            "ACCR": 0.7778,
            "n_samples": 10,
            "source": "ConTSG expected_seed_metrics + Verbalts_SAE segment_accuracy baseline",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
