import os, argparse, json, warnings
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler

from config import ModelConfig, TrainConfig, DataConfig
from tools import *
from data import ImgLogDatasetLabeled
from model import CircularUNet
from losses import SupervisedLoss

warnings.filterwarnings("ignore")

# ---------- util ---------- #
def is_dist():
    return dist.is_available() and dist.is_initialized()

def is_main_process():
    return (not is_dist()) or dist.get_rank() == 0

def setup_distributed(args):
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        if local_rank >= 0 and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    return distributed, local_rank, world_size

def cleanup_distributed():
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()

def unwrap_model(m):
    return m.module if isinstance(m, DDP) else m

def save_ckpt(path, model, optim, sched, epoch, best_metric, model_cfg, train_cfg, data_cfg):
    model_m = unwrap_model(model)
    ckpt = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model_m.state_dict(),
        "optimizer": optim.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "model_config": model_cfg.__dict__,
        "train_config": train_cfg.__dict__,
        "data_config": data_cfg.__dict__,
    }
    torch.save(ckpt, path)

def build_loader(dataset, batch_size, shuffle, num_workers, distributed, drop_last=False):
    sampler = DistributedSampler(dataset, shuffle=shuffle) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    return loader, sampler

@torch.no_grad()
def evaluate_one(model, dl_v, num_classes, device, amp_eval=False):
    model.eval()
    cm = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    spg = torch.zeros((num_classes,), device=device, dtype=torch.float64)
    sp = torch.zeros((num_classes,), device=device, dtype=torch.float64)
    sgp = torch.zeros((num_classes,), device=device, dtype=torch.float64)
    sg = torch.zeros((num_classes,), device=device, dtype=torch.float64)

    amp_ctx = autocast("cuda", enabled=amp_eval) if device.type == "cuda" else nullcontext()
    with amp_ctx:
        for xv, yv in dl_v:
            xv = xv.to(device, non_blocking=True)
            yv = yv.to(device, non_blocking=True)
            logits = model(xv)
            pred = torch.argmax(logits, dim=1)
            cm += confusion_per_class(pred, yv, num_classes)

            b_spg, b_sp, b_sgp, b_sg = cldice_stats_from_pred_target(pred, yv, num_classes)
            spg += torch.from_numpy(b_spg).to(device=device, dtype=torch.float64)
            sp += torch.from_numpy(b_sp).to(device=device, dtype=torch.float64)
            sgp += torch.from_numpy(b_sgp).to(device=device, dtype=torch.float64)
            sg += torch.from_numpy(b_sg).to(device=device, dtype=torch.float64)

    if is_dist():
        dist.all_reduce(cm, op=dist.ReduceOp.SUM)
        dist.all_reduce(spg, op=dist.ReduceOp.SUM)
        dist.all_reduce(sp, op=dist.ReduceOp.SUM)
        dist.all_reduce(sgp, op=dist.ReduceOp.SUM)
        dist.all_reduce(sg, op=dist.ReduceOp.SUM)

    _, dice = iou_dice_from_cm(cm)
    cldice = cldice_from_stats(spg, sp, sgp, sg)

    mean_dice = float(dice.mean().item())
    mean_cldice = float(cldice.mean().item())

    return {
        "cm": cm.detach().cpu(),
        "dice": dice.detach().cpu().tolist(),
        "cldice": cldice.detach().cpu().tolist(),
        "mean_dice": mean_dice,
        "mean_cldice": mean_cldice,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_ch", type=int, default=1, help="Number of input data channel")
    ap.add_argument("--num_classes", type=int, default=2, help="Number of classes (including the background class)")
    ap.add_argument("--sample_shape", type=str, default="256, 256", help="(height, width) of the input data")
    ap.add_argument("--labeled_x", type=str, required=True, help="Directory for labeled train images")
    ap.add_argument("--labeled_y", type=str, required=True, help="Directory for labeled train masks")
    ap.add_argument("--val_x", type=str, default="", help="Directory for validation image")
    ap.add_argument("--val_y", type=str, default="", help="Directory for validation mask")
    ap.add_argument("--test_x", type=str, default="", help="Directory for test image")
    ap.add_argument("--test_y", type=str, default="", help="Directory for test mask")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8, help="Batch size for labeled samples")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.set_defaults(amp=False)

    # ------------------------------------------------------------------
    # SCNP arguments
    # ------------------------------------------------------------------
    ap.add_argument(
        "--scnp_w", type=int, default=0,
        help=(
            "SCNP neighborhood window size (odd integer).  "
            "0 = disabled (default, identical to original behaviour).  "
            "Recommended starting value: 3.  "
            "For crack/fracture datasets, tuning to approximately the crack "
            "width in pixels often improves topology accuracy further."
        ),
    )
    ap.add_argument(
        "--scnp_joint", action="store_true",
        help=(
            "When set, optimise L(Z̃) + L(Z) jointly (SCNP-penalised logits "
            "plus standard logits).  Reduces the convergence delay caused by "
            "SCNP alone.  Recommended when training from scratch on a new "
            "dataset or when early convergence speed matters."
        ),
    )
    # ------------------------------------------------------------------

    args = ap.parse_args()

    distributed, local_rank, world_size = setup_distributed(args)
    os.makedirs(args.out_dir, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if distributed and local_rank >= 0 else args.device)
    else:
        device = torch.device("cpu")

    model_cfg = ModelConfig(in_ch=args.in_ch, num_classes=args.num_classes, backbone="unet", base_ch=args.base_ch, dropout=args.dropout)
    train_cfg = TrainConfig(device=str(device), epochs=args.epochs, batch=args.batch, lr=args.lr, amp=args.amp, num_workers=args.num_workers)
    h, w = map(int, args.sample_shape.split(","))
    sample_shape = (h, w)
    data_cfg = DataConfig(sample_shape=sample_shape)

    seed_everything(train_cfg.seed + (dist.get_rank() if is_dist() else 0))

    labeled_x_dirs = parse_dirs(args.labeled_x)

    ds_l = ImgLogDatasetLabeled(labeled_x_dirs, args.labeled_y, sample_shape=data_cfg.sample_shape)
    dl_l, sampler_l = build_loader(ds_l, train_cfg.batch, shuffle=True, num_workers=train_cfg.num_workers, distributed=distributed, drop_last=True)

    ds_l_eval = ImgLogDatasetLabeled(labeled_x_dirs, args.labeled_y, sample_shape=data_cfg.sample_shape)
    dl_l_eval, sampler_l_eval = build_loader(ds_l_eval, train_cfg.batch, shuffle=False, num_workers=train_cfg.num_workers, distributed=distributed, drop_last=False)

    val_loaders = []
    if args.val_x and args.val_y:
        ds_val = ImgLogDatasetLabeled(parse_dirs(args.val_x), args.val_y, sample_shape=data_cfg.sample_shape)
        dl_val, _ = build_loader(ds_val, train_cfg.batch, shuffle=False, num_workers=train_cfg.num_workers, distributed=distributed, drop_last=False)
        val_loaders.append(("valid", dl_val))
    if args.test_x and args.test_y:
        ds_test = ImgLogDatasetLabeled(parse_dirs(args.test_x), args.test_y, sample_shape=data_cfg.sample_shape)
        dl_test, _ = build_loader(ds_test, train_cfg.batch, shuffle=False, num_workers=train_cfg.num_workers, distributed=distributed, drop_last=False)
        val_loaders.append(("test", dl_test))

    model = CircularUNet(
        in_ch=model_cfg.in_ch, num_classes=model_cfg.num_classes,
        base_ch=model_cfg.base_ch, dropout=model_cfg.dropout,
    )
    model = model.to(device)

    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, output_device=device.index if device.type == "cuda" else None, find_unused_parameters=False)

    # ------------------------------------------------------------------
    # Build supervised loss (with optional SCNP)
    # ------------------------------------------------------------------
    sup_loss_fn = SupervisedLoss(
        num_classes=model_cfg.num_classes,
        ce_weight=1.0,
        dice_weight=1.0,
        scnp_w=args.scnp_w,
        scnp_joint=args.scnp_joint,
    )
    # ------------------------------------------------------------------

    optim = torch.optim.AdamW(unwrap_model(model).parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=train_cfg.epochs)
    scaler = GradScaler("cuda", enabled=(train_cfg.amp and device.type == "cuda"))

    if is_main_process():
        # Save configs including SCNP settings
        cfg_dict = {
            "model": model_cfg.__dict__,
            "train": train_cfg.__dict__,
            "data": data_cfg.__dict__,
            "scnp": {"scnp_w": args.scnp_w, "scnp_joint": args.scnp_joint},
        }
        with open(os.path.join(args.out_dir, "configs.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2, ensure_ascii=False)

        if args.scnp_w > 0:
            mode = "joint  L(Z̃)+L(Z)" if args.scnp_joint else "SCNP-only  L(Z̃)"
            print(f"[SCNP] enabled — window={args.scnp_w}, mode={mode}")
        else:
            print("[SCNP] disabled")

    best_metric = -1.0

    train_csv = os.path.join(args.out_dir, "metrics-train.csv")
    val_csv = os.path.join(args.out_dir, "metrics-valid.csv")
    test_csv = os.path.join(args.out_dir, "metrics-test.csv")

    if is_main_process():
        for p in [train_csv, val_csv, test_csv]:
            if os.path.exists(p):
                os.remove(p)
                
    last_best_path = None

    for epoch in range(1, train_cfg.epochs + 1):
        if is_main_process():
            print(f"\n===== Epoch {epoch}/{train_cfg.epochs} =====")
        if sampler_l is not None:
            sampler_l.set_epoch(epoch)
        if sampler_l_eval is not None:
            sampler_l_eval.set_epoch(epoch)

        model.train()
        loss_sum = 0.0

        for it, (xl, yl) in enumerate(dl_l, start=1):
            xl = xl.to(device, non_blocking=True)
            yl = yl.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            amp_ctx = autocast("cuda", enabled=(train_cfg.amp and device.type == "cuda")) if device.type == "cuda" else nullcontext()
            with amp_ctx:
                logits = model(xl)
                # SCNP is applied inside sup_loss_fn when scnp_w > 0.
                # No changes needed here — the training loop stays identical.
                loss, _ = sup_loss_fn(logits, yl)

            scaler.scale(loss).backward()\

            scaler.step(optim)
            scaler.update()

            loss_sum += float(loss.item())

            if is_main_process():
                lr = sched.get_last_lr()[0]
                print(f"Epoch {epoch}/{train_cfg.epochs} Iter {it}/{len(dl_l)} | lr={lr:.2e} | loss={loss_sum/it:.4f}")

        sched.step()

        train_eval = evaluate_one(unwrap_model(model), dl_l_eval, model_cfg.num_classes, device, amp_eval=False)
        val_results = {}
        for name, dl_v in val_loaders:
            val_results[name] = evaluate_one(unwrap_model(model), dl_v, model_cfg.num_classes, device, amp_eval=False)

        if is_main_process():
            train_row = {
                "epoch": epoch,
                "train_loss": loss_sum / max(1, len(dl_l)),
                "lr": sched.get_last_lr()[0],
                "mean_dice": train_eval["mean_dice"],
                "mean_cldice": train_eval["mean_cldice"],
            }
            append_metrics_csv(train_csv, train_row)

            print(f"[TRAIN-EVAL] epoch {epoch} | Dice={train_eval['mean_dice']:.4f} | clDice={train_eval['mean_cldice']:.4f}")

            for name, res in val_results.items():
                row = {"epoch": epoch, "mean_dice": res["mean_dice"], "mean_cldice": res["mean_cldice"]}
                for i, v in enumerate(res["dice"]):
                    row[f"dice_c{i}"] = v
                for i, v in enumerate(res["cldice"]):
                    row[f"cldice_c{i}"] = v
                csv_path = val_csv if name == "valid" else test_csv
                append_metrics_csv(csv_path, row)
                dice_str = ", ".join(f"{x:.4f}" for x in res["dice"])
                cldice_str = ", ".join(f"{x:.4f}" for x in res["cldice"])
                print(f"[{name.upper()}] epoch {epoch} | Dice={res['mean_dice']:.4f} | clDice={res['mean_cldice']:.4f} | Dice/class=[{dice_str}] | clDice/class=[{cldice_str}]")

        last_path = os.path.join(args.out_dir, "last.pt")
        if is_main_process():
            current_metric = None
            if val_results:
                res = val_results["valid"]
                if len(res["cldice"]) > 1:
                    fg_metric = float(np.mean(res["cldice"][1:]))
                else:
                    fg_metric = float(res["mean_cldice"])
                current_metric = fg_metric

            save_ckpt(last_path, model, optim, sched, epoch, best_metric, model_cfg, train_cfg, data_cfg)
            if current_metric is not None and current_metric > best_metric:
                best_metric = current_metric
                if last_best_path is not None and os.path.exists(last_best_path):
                    os.remove(last_best_path)
                best_path = os.path.join(args.out_dir, f"best@epoch{epoch}.pt")
                save_ckpt(best_path, model, optim, sched, epoch, best_metric, model_cfg, train_cfg, data_cfg)
                last_best_path = best_path
                print(f"Saved best checkpoint: {best_path} (mean foreground clDice={best_metric:.4f})")

        if is_dist():
            dist.barrier()

    if is_main_process():
        save_all_plots(args.out_dir, model_cfg.num_classes)

    cleanup_distributed()


if __name__ == "__main__":
    main()
