import os
import argparse
import json
import warnings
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
from model import DINOSegModel
from losses import SupervisedLoss

warnings.filterwarnings("ignore")


# ---------- 分布式工具 ----------

def is_dist():
    return dist.is_available() and dist.is_initialized()

def is_main_process():
    return (not is_dist()) or dist.get_rank() == 0

def setup_distributed():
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


# ---------- 保存 checkpoint ----------

def save_ckpt(path, model, optim, sched, epoch, best_metric,
              model_cfg, train_cfg, data_cfg):
    torch.save({
        "epoch":            epoch,
        "best_metric":      best_metric,
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer":        optim.state_dict(),
        "scheduler":        sched.state_dict() if sched is not None else None,
        "model_config":     model_cfg.__dict__,
        "train_config":     train_cfg.__dict__,
        "data_config":      data_cfg.__dict__,
    }, path)


# ---------- DataLoader ----------

def build_loader(dataset, batch_size, shuffle, num_workers,
                 distributed, drop_last=False):
    sampler = DistributedSampler(dataset, shuffle=shuffle) if distributed else None
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    return loader, sampler


# ---------- 评估 ----------

@torch.no_grad()
def evaluate_one(model, dl_v, num_classes, device, amp_eval=False):
    model.eval()

    dice_samples    = [[] for _ in range(num_classes)]
    cldice_samples  = [[] for _ in range(num_classes)]
    fg_dice_samples   = []
    fg_cldice_samples = []

    amp_ctx = (autocast("cuda", enabled=amp_eval)
               if device.type == "cuda" else nullcontext())

    with amp_ctx:
        for xv, yv in dl_v:
            xv     = xv.to(device, non_blocking=True)
            yv     = yv.to(device, non_blocking=True)
            logits = model(xv)
            pred   = torch.argmax(logits, dim=1)

            for i in range(pred.shape[0]):
                pred_i = pred[i:i+1]
                yv_i   = yv[i:i+1]

                cm_i      = confusion_per_class(pred_i, yv_i, num_classes)
                _, dice_i = iou_dice_from_cm(cm_i)
                spg_i, sp_i, sgp_i, sg_i = cldice_stats_from_pred_target(
                    pred_i, yv_i, num_classes)
                cldice_i = cldice_from_stats(
                    torch.from_numpy(spg_i).to(device=device, dtype=torch.float64),
                    torch.from_numpy(sp_i ).to(device=device, dtype=torch.float64),
                    torch.from_numpy(sgp_i).to(device=device, dtype=torch.float64),
                    torch.from_numpy(sg_i ).to(device=device, dtype=torch.float64),
                )
                for c in range(num_classes):
                    dice_samples[c].append(float(dice_i[c].item()))
                    cldice_samples[c].append(float(cldice_i[c].item()))

                pred_fg = (pred_i >= 1).long()
                yv_fg   = (yv_i   >= 1).long()
                cm_fg_i = confusion_per_class(pred_fg, yv_fg, 2)
                _, dice_fg_i = iou_dice_from_cm(cm_fg_i)
                spg_fg, sp_fg, sgp_fg, sg_fg = cldice_stats_from_pred_target(
                    pred_fg, yv_fg, 2)
                cldice_fg_i = cldice_from_stats(
                    torch.from_numpy(spg_fg).to(device=device, dtype=torch.float64),
                    torch.from_numpy(sp_fg ).to(device=device, dtype=torch.float64),
                    torch.from_numpy(sgp_fg).to(device=device, dtype=torch.float64),
                    torch.from_numpy(sg_fg ).to(device=device, dtype=torch.float64),
                )
                fg_dice_samples.append(float(dice_fg_i[1].item()))
                fg_cldice_samples.append(float(cldice_fg_i[1].item()))

    dice_np   = np.array(dice_samples,  dtype=np.float64)
    cldice_np = np.array(cldice_samples, dtype=np.float64)
    dice_mean_per_cls   = [float(np.nanmean(dice_np[c]))   for c in range(num_classes)]
    cldice_mean_per_cls = [float(np.nanmean(cldice_np[c])) for c in range(num_classes)]

    return {
        "dice":         dice_mean_per_cls,
        "cldice":       cldice_mean_per_cls,
        "mean_dice":    float(np.nanmean(dice_mean_per_cls)),
        "mean_cldice":  float(np.nanmean(cldice_mean_per_cls)),
        "fg_dice":      float(np.nanmean(fg_dice_samples)),
        "fg_cldice":    float(np.nanmean(fg_cldice_samples)),
    }


# ---------- 主函数 ----------

def main():
    ap = argparse.ArgumentParser()

    # 数据
    ap.add_argument("--num_classes",   type=int,   default=4)
    ap.add_argument("--sample_shape",  type=str,   default="256,256")
    ap.add_argument("--labeled_x",     type=str,   required=True)
    ap.add_argument("--labeled_y",     type=str,   required=True)
    ap.add_argument("--val_x",         type=str,   default="")
    ap.add_argument("--val_y",         type=str,   default="")
    ap.add_argument("--test_x",        type=str,   default="")
    ap.add_argument("--test_y",        type=str,   default="")
    ap.add_argument("--out_dir",       type=str,   required=True)
    ap.add_argument("--num_workers",   type=int,   default=4)

    # 模型
    ap.add_argument("--backbone",         type=str,   default="dinov2",
                    choices=["dinov2", "dinov3"],
                    help="骨干网络: dinov2 (patch=14) 或 dinov3 (patch=16)")
    ap.add_argument("--vit_type",        type=str,   default="small",
                    choices=["small", "base", "large"],
                    help="ViT 规模 (large 仅 dinov3 支持)")
    ap.add_argument("--decoder",         type=str,   default="mla",
                    choices=["linear", "pup", "mla", "dpt"],
                    help="解码器类型")
    ap.add_argument("--finetune_method", type=str,   default="unfrozen",
                    choices=["unfrozen", "frozen", "lora"],
                    help="编码器微调模式")
    ap.add_argument("--no_pretrained",   action="store_true",
                    help="不加载官方预训练权重")
    ap.add_argument("--pretrained_path", type=str, help="预训练模型权重文件路径")

    # 训练
    ap.add_argument("--epochs",            type=int,   default=200)
    ap.add_argument("--batch",             type=int,   default=8)
    ap.add_argument("--device",            type=str,   default="cuda")
    ap.add_argument("--lr",                type=float, default=3e-4)
    ap.add_argument("--encoder_lr_scale",  type=float, default=0.1,
                    help="编码器学习率 = lr * encoder_lr_scale; frozen 模式下无效")
    ap.add_argument("--weight_decay",      type=float, default=1e-4)
    ap.add_argument("--amp",               action="store_true")
    ap.add_argument("--no-amp",            dest="amp", action="store_false")
    ap.set_defaults(amp=True)
    ap.add_argument("--scnp_w",     type=int,  default=0,
                    help="SCNP 窗口大小，0 表示禁用（默认），建议设为裂缝宽度像素数，典型值 3")
    ap.add_argument("--scnp_joint", action="store_true",
                    help="启用时同时优化 L(Z̃)+L(Z)，减少 SCNP 引入的收敛延迟，推荐预训练模型微调时使用")

    args = ap.parse_args()

    distributed, local_rank, world_size = setup_distributed()
    os.makedirs(args.out_dir, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device(
            f"cuda:{local_rank}" if distributed and local_rank >= 0
            else args.device
        )
    else:
        device = torch.device("cpu")

    # ---- configs ----
    model_cfg = ModelConfig(
        num_classes=args.num_classes,
        backbone=args.backbone,
        vit_type=args.vit_type,
        decoder_type=args.decoder,
        finetune_method=args.finetune_method,
        pretrained=not args.no_pretrained, 
        pretrained_path=args.pretrained_path
    )
    train_cfg = TrainConfig(
        device=str(device),
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale,
        amp=args.amp,
        num_workers=args.num_workers,
        scnp_w=args.scnp_w,
        scnp_joint=args.scnp_joint,
    )
    h, w = map(int, args.sample_shape.split(","))
    data_cfg = DataConfig(
        sample_shape=(h, w), 
        labeled_x=args.labeled_x, 
        labeled_y=args.labeled_y, 
        val_x=args.val_x, 
        val_y=args.val_y, 
        test_x=args.test_x, 
        test_y=args.test_y, 
        out_dir=args.out_dir
        )

    seed_everything(train_cfg.seed + (dist.get_rank() if is_dist() else 0))

    # ---- 数据集 ----
    labeled_x_dirs = parse_dirs(args.labeled_x)

    ds_l      = ImgLogDatasetLabeled(labeled_x_dirs, args.labeled_y,
                                     sample_shape=data_cfg.sample_shape)
    dl_l, sampler_l = build_loader(ds_l, train_cfg.batch, shuffle=True,
                                   num_workers=train_cfg.num_workers,
                                   distributed=distributed, drop_last=True)

    ds_l_eval = ImgLogDatasetLabeled(labeled_x_dirs, args.labeled_y,
                                     sample_shape=data_cfg.sample_shape)
    dl_l_eval, sampler_l_eval = build_loader(ds_l_eval, train_cfg.batch,
                                             shuffle=False,
                                             num_workers=train_cfg.num_workers,
                                             distributed=distributed,
                                             drop_last=False)

    val_loaders = []
    if args.val_x and args.val_y:
        ds_val = ImgLogDatasetLabeled(parse_dirs(args.val_x), args.val_y,
                                      sample_shape=data_cfg.sample_shape)
        dl_val, _ = build_loader(ds_val, train_cfg.batch, shuffle=False,
                                 num_workers=train_cfg.num_workers,
                                 distributed=distributed)
        val_loaders.append(("valid", dl_val))
    if args.test_x and args.test_y:
        ds_test = ImgLogDatasetLabeled(parse_dirs(args.test_x), args.test_y,
                                       sample_shape=data_cfg.sample_shape)
        dl_test, _ = build_loader(ds_test, train_cfg.batch, shuffle=False,
                                  num_workers=train_cfg.num_workers,
                                  distributed=distributed)
        val_loaders.append(("test", dl_test))

    # ---- 模型 ----
    model = DINOSegModel(
        backbone=model_cfg.backbone,
        num_classes=model_cfg.num_classes,
        vit_type=model_cfg.vit_type,
        decoder_type=model_cfg.decoder_type,
        finetune_method=model_cfg.finetune_method,
        pretrained=model_cfg.pretrained,
        pretrained_path=model_cfg.pretrained_path if model_cfg.pretrained_path else "",
        dinov3_mask_k_bias=model_cfg.dinov3_mask_k_bias,
    ).to(device)

    # 把实际使用的 mask_k_bias 写回 model_cfg，确保 checkpoint 里记录正确
    model_cfg.dinov3_mask_k_bias = unwrap_model(model).dinov3_mask_k_bias

    if distributed:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            find_unused_parameters=(model_cfg.finetune_method == "frozen"),
        )

    # ---- 优化器: encoder / decoder 分组学习率 ----
    m = unwrap_model(model)
    if model_cfg.finetune_method == "frozen":
        # encoder 参数全部冻结，只优化 decoder
        param_groups = [{"params": m.decoder.parameters(), "lr": train_cfg.lr}]
    else:
        enc_lr = train_cfg.lr * train_cfg.encoder_lr_scale
        param_groups = [
            {"params": m.encoder.parameters(), "lr": enc_lr},
            {"params": m.decoder.parameters(), "lr": train_cfg.lr},
        ]

    optim  = torch.optim.AdamW(param_groups, weight_decay=train_cfg.weight_decay)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=train_cfg.epochs)
    scaler = GradScaler("cuda", enabled=(train_cfg.amp and device.type == "cuda"))

    sup_loss_fn = SupervisedLoss(
        num_classes=model_cfg.num_classes, ce_weight=1.0, dice_weight=1.0,
        scnp_w=args.scnp_w, scnp_joint=args.scnp_joint,
    )

    if is_main_process():
        with open(os.path.join(args.out_dir, "configs.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "model": model_cfg.__dict__,
                "train": train_cfg.__dict__,
                "data":  data_cfg.__dict__,
            }, f, indent=2, ensure_ascii=False)

    best_metric   = -1.0
    last_best_path = None
    train_csv = os.path.join(args.out_dir, "metrics-train.csv")
    val_csv   = os.path.join(args.out_dir, "metrics-valid.csv")
    test_csv  = os.path.join(args.out_dir, "metrics-test.csv")

    if is_main_process():
        for p in [train_csv, val_csv, test_csv]:
            if os.path.exists(p):
                os.remove(p)

    # ---- 训练循环 ----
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
            amp_ctx = (autocast("cuda", enabled=(train_cfg.amp and
                                                  device.type == "cuda"))
                       if device.type == "cuda" else nullcontext())
            with amp_ctx:
                logits     = model(xl)
                loss, _    = sup_loss_fn(logits, yl)

            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            loss_sum += float(loss.item())

            if is_main_process():
                enc_lr_now = optim.param_groups[0]["lr"]
                dec_lr_now = optim.param_groups[-1]["lr"]
                print(f"  Iter {it}/{len(dl_l)} | "
                      f"enc_lr={enc_lr_now:.2e} dec_lr={dec_lr_now:.2e} | "
                      f"loss={loss_sum/it:.4f}")

        sched.step()

        # ---- 评估 ----
        train_eval  = evaluate_one(unwrap_model(model), dl_l_eval,
                                   model_cfg.num_classes, device)
        val_results = {}
        for name, dl_v in val_loaders:
            val_results[name] = evaluate_one(unwrap_model(model), dl_v,
                                              model_cfg.num_classes, device)

        if is_main_process():
            def fmt(x): return "nan" if np.isnan(x) else f"{x:.4f}"

            train_row = {
                "epoch":       epoch,
                "train_loss":  loss_sum / max(1, len(dl_l)),
                "enc_lr":      optim.param_groups[0]["lr"],
                "dec_lr":      optim.param_groups[-1]["lr"],
                "mean_dice":   train_eval["mean_dice"],
                "mean_cldice": train_eval["mean_cldice"],
                "fg_dice":     train_eval["fg_dice"],
                "fg_cldice":   train_eval["fg_cldice"],
            }
            for i, v in enumerate(train_eval["dice"]):
                train_row[f"dice_c{i}"] = "nan" if np.isnan(v) else v
            for i, v in enumerate(train_eval["cldice"]):
                train_row[f"cldice_c{i}"] = "nan" if np.isnan(v) else v
            append_metrics_csv(train_csv, train_row)

            dice_str   = ", ".join(fmt(x) for x in train_eval["dice"])
            cldice_str = ", ".join(fmt(x) for x in train_eval["cldice"])
            print(f"[TRAIN] Dice={train_eval['mean_dice']:.4f} | "
                  f"clDice={train_eval['mean_cldice']:.4f} | "
                  f"fg_Dice={train_eval['fg_dice']:.4f} | "
                  f"fg_clDice={train_eval['fg_cldice']:.4f} | "
                  f"per-class Dice=[{dice_str}] clDice=[{cldice_str}]")

            for name, res in val_results.items():
                row = {
                    "epoch": epoch,
                    "mean_dice":   res["mean_dice"],
                    "mean_cldice": res["mean_cldice"],
                    "fg_dice":     res["fg_dice"],
                    "fg_cldice":   res["fg_cldice"],
                }
                for i, v in enumerate(res["dice"]):
                    row[f"dice_c{i}"] = "nan" if np.isnan(v) else v
                for i, v in enumerate(res["cldice"]):
                    row[f"cldice_c{i}"] = "nan" if np.isnan(v) else v
                csv_path = val_csv if name == "valid" else test_csv
                append_metrics_csv(csv_path, row)
                d_str  = ", ".join(fmt(x) for x in res["dice"])
                cd_str = ", ".join(fmt(x) for x in res["cldice"])
                print(f"[{name.upper()}] Dice={res['mean_dice']:.4f} | "
                      f"clDice={res['mean_cldice']:.4f} | "
                      f"fg_Dice={res['fg_dice']:.4f} | "
                      f"fg_clDice={res['fg_cldice']:.4f} | "
                      f"per-class Dice=[{d_str}] clDice=[{cd_str}]")

            # ---- 保存 checkpoint ----
            last_path = os.path.join(args.out_dir, "last.pt")
            save_ckpt(last_path, model, optim, sched, epoch, best_metric,
                      model_cfg, train_cfg, data_cfg)

            current_metric = (val_results["valid"]["fg_cldice"]
                              if val_results else None)
            if current_metric is not None and current_metric > best_metric:
                best_metric = current_metric
                if last_best_path and os.path.exists(last_best_path):
                    os.remove(last_best_path)
                best_path = os.path.join(
                    args.out_dir, f"best@epoch{epoch}.pt")
                save_ckpt(best_path, model, optim, sched, epoch, best_metric,
                          model_cfg, train_cfg, data_cfg)
                last_best_path = best_path
                print(f"Saved best: {best_path}  (fg_clDice={best_metric:.4f})")

        if is_dist():
            dist.barrier()

    if is_main_process():
        save_all_plots(args.out_dir, model_cfg.num_classes)

    cleanup_distributed()


if __name__ == "__main__":
    main()
