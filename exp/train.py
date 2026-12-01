from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, TextIO, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from data_provider.sliding_window import (
    SeriesStats,
    create_dataloaders,
)
from layers.clustered_head import ClusteredAdaptiveCDEHead  
from models import LeapTSModel 


def set_seed(seed: int) -> None:
    random.seed(seed)
    np_random = __import__("numpy").random
    np_random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_amp_context(enabled: bool):
    return torch.cuda.amp.autocast if enabled else torch.cuda.amp.autocast(enabled=False)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    pred_len: int,
    huber_beta: float,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_steps = 0

    amp_ctx = maybe_amp_context(scaler is not None)

    for seq_x, seq_y, seq_x_mark, _ in loader:
        context = seq_x.to(device, non_blocking=True)
        target = seq_y[:, -pred_len:, :].to(device, non_blocking=True)
        time_feats = seq_x_mark.to(device, non_blocking=True)

        with amp_ctx():
            forecast, base_pred, residual_pred = model(
                context, time_feats=time_feats, return_components=True
            )
            forecast = forecast.permute(0, 2, 1)
            base_pred = base_pred.permute(0, 2, 1)
            residual_pred = residual_pred.permute(0, 2, 1)

            residual_target = target - base_pred

            forecast_loss = F.smooth_l1_loss(forecast, target, beta=huber_beta)
            base_loss = F.smooth_l1_loss(base_pred, target, beta=huber_beta)
            # Subtracting the same base on both sides makes this repeat the forecast loss.
            residual_loss = F.smooth_l1_loss(
                forecast - base_pred, residual_target, beta=huber_beta
            )
            loss = forecast_loss + base_loss + residual_loss

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item()
        total_steps += 1

    return total_loss / max(1, total_steps)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    stats: SeriesStats,
    pred_len: int,
    aggregate_by: str = "batch",
) -> Dict[str, float]:
    model.eval()
    mean_t, std_t = stats.as_torch(device)
    mean_t = mean_t.view(1, 1, -1)
    std_t = std_t.view(1, 1, -1)

    agg = aggregate_by.lower()
    if agg not in {"batch", "element"}:
        raise ValueError(f"Unsupported aggregation '{aggregate_by}', choose 'batch' or 'element'.")
    # Element aggregation gives each prediction equal weight, even in a partial batch.
    reduce_mode = "sum" if agg == "element" else "mean"

    total_loss = 0.0
    total_mae = 0.0
    total_raw_mse = 0.0
    total_raw_mae = 0.0
    total_elems = 0
    total_norm_ss = 0.0
    total_norm_var = 0.0
    total_batches = 0

    for seq_x, seq_y, seq_x_mark, _ in loader:
        context = seq_x.to(device, non_blocking=True)
        target = seq_y[:, -pred_len:, :].to(device, non_blocking=True)
        time_feats = seq_x_mark.to(device, non_blocking=True)

        pred = model(context, time_feats=time_feats).permute(0, 2, 1)
        loss = F.mse_loss(pred, target, reduction=reduce_mode)
        mae = F.l1_loss(pred, target, reduction=reduce_mode)

        pred_raw = pred * std_t + mean_t
        target_raw = target * std_t + mean_t
        raw_mse = F.mse_loss(pred_raw, target_raw, reduction=reduce_mode)
        raw_mae = F.l1_loss(pred_raw, target_raw, reduction=reduce_mode)

        norm_residual = pred - target
        norm_ss = torch.sum(norm_residual.pow(2)).item()
        target_centered = target - target.mean(dim=0, keepdim=True)
        norm_var = torch.sum(target_centered.pow(2)).item()

        elems = target.numel()
        if agg == "element":
            total_elems += elems
        total_loss += loss.item()
        total_mae += mae.item()
        total_raw_mse += raw_mse.item()
        total_raw_mae += raw_mae.item()
        total_norm_ss += norm_ss
        total_norm_var += max(norm_var, 1e-6)
        total_batches += 1

    denom = total_elems if agg == "element" else total_batches
    if denom == 0:
        return {k: float("nan") for k in ["loss", "mae", "raw_mse", "raw_mae", "raw_rmse", "rse"]}

    avg_loss = total_loss / denom
    avg_mae = total_mae / denom
    avg_raw_mse = total_raw_mse / denom
    avg_raw_mae = total_raw_mae / denom
    raw_rmse = math.sqrt(max(avg_raw_mse, 0.0))
    rse = total_norm_ss / total_norm_var if total_norm_var > 0 else float("nan")

    return {
        "loss": avg_loss,
        "mae": avg_mae,
        "raw_mse": avg_raw_mse,
        "raw_mae": avg_raw_mae,
        "raw_rmse": raw_rmse,
        "rse": rse,
    }



def create_logger(log_path: Path) -> Tuple[TextIO, callable]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fp = log_path.open("w", encoding="utf-8")

    def _log(msg: str) -> None:
        fp.write(msg + "\n")
        fp.flush()
        print(msg, flush=True)

    return fp, _log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train clustered hierarchical head with Neural CDE and time feature fusion."
    )
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument(
        "--label_len",
        type=int,
        default=None,
        help="Decoder label length. Defaults to seq_len // 2.",
    )
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--huber_beta", type=float, default=1.0, help="Beta parameter for Huber (smooth L1) loss.")
    parser.add_argument("--head_dropout", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--input_dropout", type=float, default=0.0)
    parser.add_argument("--revin", dest="revin", action="store_true")
    parser.add_argument("--no_revin", dest="revin", action="store_false")
    parser.add_argument("--no_revin_affine", action="store_true")
    parser.add_argument("--revin_subtract_last", action="store_true")
    parser.add_argument("--no_pos_encoding", action="store_true", help="Disable learnable positional encoding.")
    parser.add_argument("--features", type=str, default="M")
    parser.add_argument("--target", type=str, default="OT")
    parser.add_argument("--freq", type=str, default="h")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=6)
    parser.add_argument("--persistent_workers", dest="persistent_workers", action="store_true")
    parser.add_argument("--no_persistent_workers", dest="persistent_workers", action="store_false")
    parser.add_argument("--pin_memory", dest="pin_memory", action="store_true")
    parser.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default=str(PACKAGE_ROOT / "results" ))
    parser.add_argument("--log_dir", type=str, default=str(PACKAGE_ROOT / "logs" ))
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--amp", dest="amp", action="store_true")
    parser.add_argument("--no_amp", dest="amp", action="store_false")
    parser.add_argument("--cde_activation", type=str, default="gelu", choices=["gelu", "relu", "tanh"])
    parser.add_argument("--cde_min_dt", type=float, default=0.01)
    parser.add_argument("--cde_max_dt", type=float, default=10.0)
    parser.add_argument("--length_tau", type=float, default=0.5, help="Soft mask temperature for lengths.")
    parser.add_argument("--num_clusters", type=int, default=4, help="Number of controller clusters.")
    parser.add_argument("--clustering_iters", type=int, default=10, help="Iterations for similarity clustering.")
    parser.add_argument("--controller_hidden_dim", type=int, default=None, help="Hidden width of controller MLP.")
    parser.add_argument("--controller_layers", type=int, default=2, help="Depth of controller MLP.")
    parser.add_argument("--head_hidden_dim", type=int, default=None, help="Hidden width of decision head MLPs.")
    parser.add_argument("--head_mlp_layers", type=int, default=2, help="Depth of decision head MLPs.")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="none",
        choices=["none", "cosine", "step", "plateau"],
        help="Learning rate scheduler strategy.",
    )
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum LR for cosine/plateau schedulers.")
    parser.add_argument("--lr_gamma", type=float, default=0.5, help="Decay factor for step/plateau schedulers.")
    parser.add_argument("--lr_step_size", type=int, default=10, help="Step size for StepLR.")
    parser.add_argument("--lr_patience", type=int, default=3, help="Patience for ReduceLROnPlateau.")
    parser.set_defaults(
        revin=True,
        persistent_workers=True,
        pin_memory=True,
        amp=True,
    )
    args = parser.parse_args()
    if args.label_len is None:
        args.label_len = args.seq_len // 2
    return args


def build_dataloaders(args: argparse.Namespace):
    data_path = Path(args.data_path)
    train_loader, val_loader, test_loader, stats = create_dataloaders(
        root_path=str(data_path.parent),
        data_path=data_path.name,
        data_name=data_path.stem,
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        features=args.features,
        target=args.target,
        freq=args.freq,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    def _wrap(loader, shuffle: bool, workers: int) -> DataLoader:
        kwargs = dict(
            batch_size=args.batch_size,
            shuffle=shuffle,
            drop_last=False,
            num_workers=workers,
            pin_memory=args.pin_memory or (args.device.startswith("cuda")),
        )
        if workers > 0:
            kwargs["prefetch_factor"] = args.prefetch_factor
            kwargs["persistent_workers"] = args.persistent_workers
        return DataLoader(loader.dataset, **kwargs)

    train = _wrap(train_loader, True, args.num_workers)
    eval_workers = max(1, args.num_workers // 2) if args.num_workers > 0 else 0
    val = _wrap(val_loader, False, eval_workers)
    test = _wrap(test_loader, False, eval_workers)

    return train, val, test, stats


def build_scheduler(optimizer: torch.optim.Optimizer, args: argparse.Namespace):
    name = args.lr_scheduler.lower()
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.min_lr)
    if name == "step":
        return StepLR(optimizer, step_size=max(1, args.lr_step_size), gamma=args.lr_gamma)
    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            factor=args.lr_gamma,
            patience=max(1, args.lr_patience),
            min_lr=args.min_lr,
        )
    return None


def initialize_variable_clusters(
    model: LeapTSModel,
    loader: DataLoader,
    device: torch.device,
    log_fn,
) -> None:
    if not isinstance(model.head, ClusteredAdaptiveCDEHead):
        return
    if model.head.has_fixed_clusters():
        return
    if model.head.num_clusters <= 1:
        assignments = torch.zeros(model.head.n_vars, dtype=torch.long)
        model.head.set_fixed_cluster_assignments(assignments)
        log_fn("Single cluster requested; using all-zero variable assignments.")
        return

    train_dataset = loader.dataset
    if not hasattr(train_dataset, "data_x"):
        raise RuntimeError("Training dataset does not expose data_x for clustering.")
    data_x = getattr(train_dataset, "data_x")
    if data_x is None or len(data_x) == 0:
        raise RuntimeError("Training dataset is empty; cannot derive clusters.")

    log_fn("Deriving variable clusters directly from training CSV data ...")
    series = torch.from_numpy(data_x).to(dtype=torch.float32)  # (time, n_vars) on CPU
    var_features = series.transpose(0, 1).unsqueeze(0)  # (1, n_vars, time)
    if device.type == "cuda":
        var_features = var_features.to(device, non_blocking=True)
    assignments = model.head.compute_cluster_assignments(var_features)
    model.head.set_fixed_cluster_assignments(assignments.detach().cpu())
    log_fn(f"Fixed cluster assignments computed for {model.head.num_clusters} groups.")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset_name = Path(args.data_path).stem
    log_path = (
        Path(args.log_dir)
        / f"{dataset_name}_{args.seq_len}_{args.pred_len}_leapts.log"
    )
    log_fp, log = create_logger(log_path)

    device = torch.device(args.device)
    log("Args in experiment:")
    log(str(args))
    if device.type == "cuda":
        log(f"Use GPU: {device}")
    else:
        log("Use CPU")

    train_loader, val_loader, test_loader, stats = build_dataloaders(args)

    sample_seq_x, _, sample_seq_x_mark, _ = train_loader.dataset[0]
    n_vars = sample_seq_x.shape[-1]
    time_feat_dim = sample_seq_x_mark.shape[-1] if sample_seq_x_mark is not None else 0
    log(f"Time feature dim: {time_feat_dim}")

    run_name = (
        f"{args.seq_len}_{args.pred_len}_LeapTS_{dataset_name}"
        f"_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}"
        f"_clusters{args.num_clusters}"
    )
    log(
        ">>>>>>>start training : "
        f"{run_name}"
        ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>"
    )
    log(f"train {len(train_loader.dataset)}")
    log(f"val {len(val_loader.dataset)}")
    log(f"test {len(test_loader.dataset)}")

    model = LeapTSModel(
        n_vars=n_vars,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        hidden_dim=args.head_hidden_dim or args.hidden_dim,
        controller_hidden_dim=args.controller_hidden_dim or args.hidden_dim,
        controller_layers=args.controller_layers,
        head_mlp_layers=args.head_mlp_layers,
        pos_encoding=not args.no_pos_encoding,
        head_dropout=args.head_dropout,
        temperature=args.temperature,
        input_dropout=args.input_dropout,
        revin=args.revin,
        revin_affine=not args.no_revin_affine,
        revin_subtract_last=args.revin_subtract_last,
        cde_activation=args.cde_activation,
        cde_min_dt=args.cde_min_dt,
        cde_max_dt=args.cde_max_dt,
        num_clusters=args.num_clusters,
        clustering_iters=args.clustering_iters,
        time_feat_dim=time_feat_dim,
        length_tau=args.length_tau,
    ).to(device)

    initialize_variable_clusters(model, train_loader, device, log)

    param_count = sum(p.numel() for p in model.parameters())
    trainable_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(
        "Model parameter counts -> total: "
        f"{param_count:,}, trainable: {trainable_param_count:,}"
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_val = float("inf")
    best_state: Dict[str, torch.Tensor] | None = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            args.pred_len,
            args.huber_beta,
        )
        val_metrics = evaluate(model, val_loader, device, stats, args.pred_len, aggregate_by="batch")
        test_metrics = evaluate(model, test_loader, device, stats, args.pred_len, aggregate_by="element")
        elapsed = time.time() - start

        log(f"Epoch: {epoch} cost time: {elapsed}")
        log(
            f"Epoch: {epoch}, Steps: {len(train_loader)} | "
            f"Train Loss: {train_loss:.7f} Vali Loss: {val_metrics['loss']:.7f} "
            f"Test Loss: {test_metrics['loss']:.7f}"
        )

        current_val = val_metrics["loss"]
        if current_val < best_val:
            prev_val = best_val
            best_val = current_val
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
            log(
                "Validation loss decreased ({} --> {}).  Saving model ...".format(
                    "inf" if math.isinf(prev_val) else f"{prev_val:.6f}",
                    f"{current_val:.6f}",
                )
            )
        else:
            patience_counter += 1
            log(f"EarlyStopping counter: {patience_counter} out of {args.patience}")

        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_metrics["loss"])
            else:
                scheduler.step()
        lr_val = optimizer.param_groups[0]["lr"]
        log(f"Current learning rate: {lr_val}")

        if patience_counter >= args.patience:
            log("Early stopping")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_test = evaluate(model, test_loader, device, stats, args.pred_len, aggregate_by="element")
    log(
        ">>>>>>>testing : "
        f"{dataset_name}_{args.seq_len}_{args.pred_len}_LeapTS<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    )
    log(f"test {len(test_loader.dataset)}")
    log(
        f"mse:{final_test['loss']:.9f}, "
        f"mae:{final_test['mae']:.9f}, "
        f"rse:{final_test['rse']:.9f}"
    )
    log_fp.close()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "run_summary.txt"
    lines = [
        "LeapTS run",
        time.strftime("Finished at %Y-%m-%d %H:%M:%S"),
        "",
        "Arguments:",
    ]
    for key, value in sorted(vars(args).items()):
        lines.append(f"  {key}: {value}")
    lines.append(f"  time_feat_dim: {time_feat_dim}")
    lines.append("")
    lines.append("Best validation loss: %.6f" % best_val)
    lines.append("Final test metrics:")
    for key, value in final_test.items():
        lines.append(f"  {key}: {value:.6f}")
    summary_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
