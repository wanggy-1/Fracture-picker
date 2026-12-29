"""
Evaluate model on samples with triple-class segmentation labels. 
The model's inputs are triple-channel arrays of raw image logs (x3).
(e.g., 0: background, 1: natural fracture (NF), 2: drilling-induced tensile fracture (DITF))
"""


import os, csv, argparse, sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from tools import (
    parse_dirs,
    confusion_per_class,
    iou_dice_from_cm,
    cldice_stats_from_pred_target,
    cldice_from_stats,
    ap_from_prob_gt,
)
from data import ImgLogDatasetUnlabeled, ImgLogDatasetLabeled
from model import DINOSegModel
sys.path.append("../..")
import utils.imglogio as ilio


def load_model(ckpt_path: str, device: str):
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    mcfg  = ckpt["model_config"]
    model = DINOSegModel(
        backbone=mcfg.get("backbone", "dinov2"),
        num_classes=mcfg["num_classes"],
        vit_type=mcfg.get("vit_type", "small"),
        decoder_type=mcfg.get("decoder_type", "mla"),
        finetune_method=mcfg.get("finetune_method", "unfrozen"),
        pretrained=False,
        dinov3_mask_k_bias=mcfg.get("dinov3_mask_k_bias", False),
        swint_size=mcfg.get("swint_size", "tiny"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, mcfg


def _write_sample_metrics_csv(csv_path: str, rows, num_classes: int):
    fieldnames = ["filename"]
    fieldnames += [f"dice_c{i}"   for i in range(num_classes)]
    fieldnames += [f"iou_c{i}"    for i in range(num_classes)]
    fieldnames += [f"ap_c{i}"     for i in range(num_classes)]
    fieldnames += [f"cldice_c{i}" for i in range(num_classes)]
    fieldnames += ["dice_foreground", "iou_foreground", "mAP_foreground",
                   "mAP_all_classes", "cldice_foreground"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x_dir", type=str, required=True, help="Image directory")
    ap.add_argument("--y_dir", type=str, default="", help="Mask directory")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory")
    ap.add_argument("--sample_shape", type=str, default="256, 256", help="(heigh, width) of the image")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_mask = os.path.join(args.out_dir, "mask")
    os.makedirs(out_mask, exist_ok=True)
    out_image = os.path.join(args.out_dir, "image")
    os.makedirs(out_image, exist_ok=True)
    out_prob = os.path.join(args.out_dir, "prob")
    os.makedirs(out_prob, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, mcfg = load_model(args.ckpt, str(device))
    x_dirs = parse_dirs(args.x_dir)
    num_classes = int(mcfg["num_classes"])
    
    h, w = map(int, args.sample_shape.split(","))
    sample_shape = (h, w)

    # The samples have labels.
    if args.y_dir:
        ds = ImgLogDatasetLabeled(x_dirs, args.y_dir, sample_shape=sample_shape, return_filename=True)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        cm = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
        spg = torch.zeros((num_classes,), dtype=torch.float64, device=device)
        sp = torch.zeros((num_classes,), dtype=torch.float64, device=device)
        sgp = torch.zeros((num_classes,), dtype=torch.float64, device=device)
        sg = torch.zeros((num_classes,), dtype=torch.float64, device=device)

        sample_rows = []

        for i, (xb, yb, fb) in enumerate(dl):
            print("Batch [%d/%d]" % (i+1, len(dl)))
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            pred = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)

            yb = yb.to(device, non_blocking=True)
            pred_t = torch.from_numpy(pred).to(device)

            # dataset-level metrics
            cm += confusion_per_class(pred_t, yb, num_classes)
            s_spg, s_sp, s_sgp, s_sg = cldice_stats_from_pred_target(pred_t, yb, num_classes)
            spg += torch.as_tensor(s_spg, device=device, dtype=torch.float64)
            sp += torch.as_tensor(s_sp, device=device, dtype=torch.float64)
            sgp += torch.as_tensor(s_sgp, device=device, dtype=torch.float64)
            sg += torch.as_tensor(s_sg, device=device, dtype=torch.float64)

            # per-sample save + per-sample metrics
            for j, fn in enumerate(tqdm(fb, desc="Evaluating")):
                # Load image log and ground-truth mask.
                log_path = os.path.join(x_dirs[0], f"{fn}.npz")
                mask_path = os.path.join(args.y_dir, f"{fn}.npz")
                log_zip = ilio.read_npz(log_path)
                mask_zip = ilio.read_npz(mask_path)
                # Save probability (NF).
                prob_zip_nf = log_zip.copy()
                prob_zip_nf["data"] = prob[j, 1]
                prob_zip_nf["data_unit"] = None
                prob_path = os.path.join(out_prob, f"{fn}-NF.npz")
                ilio.write_npz(prob_path, prob_zip_nf)
                # Save probability (DITF).
                prob_zip_ditf = log_zip.copy()
                prob_zip_ditf["data"] = prob[j, 2]
                prob_zip_ditf["data_unit"] = None
                prob_path = os.path.join(out_prob, f"{fn}-DITF.npz")
                ilio.write_npz(prob_path, prob_zip_ditf)
                # Save predicted mask.
                pred_zip = log_zip.copy()
                pred_zip["data"] = pred[j]
                pred_zip["data_unit"] = None
                pred_path = os.path.join(out_mask, f"{fn}.npz")
                ilio.write_npz(pred_path, pred_zip)
                # Save image.
                fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
                # Subplot 1: image log.
                ax[0, 0].set_title("Image log")
                ilio.plot_image_log(
                    log=log_zip, 
                    cbar_label="Amplitude", 
                    cmap="afmhot", 
                    vmin=None, vmax=None, 
                    use_ax=ax[0, 0] 
                )
                # Subplot 2: probability map (NF).
                ax[0, 1].set_title("NF probability")
                ilio.plot_image_log(
                    log=prob_zip_nf, 
                    cbar_label="Probability", 
                    cmap="jet", 
                    vmin=0, vmax=1, 
                    use_ax=ax[0, 1]
                )
                # Subplot 3: probability map (DITF).
                ax[0, 2].set_title("DITF probability")
                ilio.plot_image_log(
                    log=prob_zip_ditf, 
                    cbar_label="Probability", 
                    cmap="jet", 
                    vmin=0, vmax=1, 
                    use_ax=ax[0, 2]
                )
                # Subplot 4: image log & predicted fracture mask.
                ax[1, 0].set_title("Pred mask")
                ilio.plot_image_log_mask_multiclass(
                    log=log_zip, 
                    mask=pred_zip, 
                    cmap="gray", 
                    class_names=["BG", "NF", "DITF"], 
                    colors=[[0, 0, 0], [255, 0, 0], [0, 255, 0]], 
                    vmin=None, vmax=None, 
                    use_ax=ax[1, 0]
                )
                # Subplot 5: image log & ground truth mask.
                ax[1, 1].set_title("Ground truth")
                ilio.plot_image_log_mask_multiclass(
                    log=log_zip, 
                    mask=mask_zip, 
                    cmap="gray", 
                    class_names=["BG", "NF", "DITF"], 
                    colors=[[0, 0, 0], [255, 0, 0], [0, 255, 0]],  
                    vmin=None, vmax=None, 
                    use_ax=ax[1, 1]
                )
                # Remove subplot 6.
                ax[1, 2].remove()
                
                fig.tight_layout()
                image_path = os.path.join(out_image, f"{fn}.png")
                fig.savefig(image_path)
                plt.close()

                pred_j = pred_t[j:j+1]
                gt_j = yb[j:j+1]
                cm_j = confusion_per_class(pred_j, gt_j, num_classes)
                iou_j, dice_j = iou_dice_from_cm(cm_j)

                spg_j, sp_j, sgp_j, sg_j = cldice_stats_from_pred_target(pred_j, gt_j, num_classes)
                cldice_j = cldice_from_stats(
                    torch.as_tensor(spg_j, device=device, dtype=torch.float64),
                    torch.as_tensor(sp_j, device=device, dtype=torch.float64),
                    torch.as_tensor(sgp_j, device=device, dtype=torch.float64),
                    torch.as_tensor(sg_j, device=device, dtype=torch.float64),
                )

                # foreground dice & iou & cldice: binarize all foreground classes to 1
                pred_fg = (pred_j >= 1).long()
                gt_fg   = (gt_j   >= 1).long()
                cm_fg = confusion_per_class(pred_fg, gt_fg, 2)
                iou_fg_t, dice_fg_t = iou_dice_from_cm(cm_fg)
                dice_fg = float(dice_fg_t[1].item())
                iou_fg  = float(iou_fg_t[1].item())
                spg_fg, sp_fg, sgp_fg, sg_fg = cldice_stats_from_pred_target(pred_fg, gt_fg, 2)
                cldice_fg_t = cldice_from_stats(
                    torch.as_tensor(spg_fg, device=device, dtype=torch.float64),
                    torch.as_tensor(sp_fg, device=device, dtype=torch.float64),
                    torch.as_tensor(sgp_fg, device=device, dtype=torch.float64),
                    torch.as_tensor(sg_fg, device=device, dtype=torch.float64),
                )
                cldice_fg = float(cldice_fg_t[1].item())

                row = {"filename": fn}
                for c in range(num_classes):
                    v = float(dice_j[c].item())
                    row[f"dice_c{c}"] = "nan" if np.isnan(v) else f"{v:.6f}"
                for c in range(num_classes):
                    v = float(iou_j[c].item())
                    row[f"iou_c{c}"] = "nan" if np.isnan(v) else f"{v:.6f}"
                ap_per_cls_j, mAP_fg_j, mAP_all_j = ap_from_prob_gt(
                    prob[j], gt_j.cpu().numpy().squeeze(0), num_classes)
                for c in range(num_classes):
                    v = ap_per_cls_j[c]
                    row[f"ap_c{c}"] = "nan" if np.isnan(v) else f"{v:.6f}"
                for c in range(num_classes):
                    v = float(cldice_j[c].item())
                    row[f"cldice_c{c}"] = "nan" if np.isnan(v) else f"{v:.6f}"
                row["dice_foreground"]   = "nan" if np.isnan(dice_fg)    else f"{dice_fg:.6f}"
                row["iou_foreground"]    = "nan" if np.isnan(iou_fg)     else f"{iou_fg:.6f}"
                row["mAP_foreground"]    = "nan" if np.isnan(mAP_fg_j)   else f"{mAP_fg_j:.6f}"
                row["mAP_all_classes"]   = "nan" if np.isnan(mAP_all_j)  else f"{mAP_all_j:.6f}"
                row["cldice_foreground"] = "nan" if np.isnan(cldice_fg)  else f"{cldice_fg:.6f}"
                sample_rows.append(row)

        # overall metrics: sample-level nanmean
        def col_nanmean(rows, key):
            vals = []
            for r in rows:
                v = r[key]
                vals.append(float("nan") if v == "nan" else float(v))
            return float(np.nanmean(vals))

        dice_per_cls   = [col_nanmean(sample_rows, f"dice_c{c}")   for c in range(num_classes)]
        iou_per_cls    = [col_nanmean(sample_rows, f"iou_c{c}")    for c in range(num_classes)]
        ap_per_cls     = [col_nanmean(sample_rows, f"ap_c{c}")     for c in range(num_classes)]
        cldice_per_cls = [col_nanmean(sample_rows, f"cldice_c{c}") for c in range(num_classes)]
        mean_dice      = float(np.nanmean(dice_per_cls))
        mean_iou       = float(np.nanmean(iou_per_cls))
        mean_cldice    = float(np.nanmean(cldice_per_cls))
        mean_dice_fg   = col_nanmean(sample_rows, "dice_foreground")
        mean_iou_fg    = col_nanmean(sample_rows, "iou_foreground")
        mean_mAP_fg    = col_nanmean(sample_rows, "mAP_foreground")
        mean_mAP_all   = col_nanmean(sample_rows, "mAP_all_classes")
        mean_cldice_fg = col_nanmean(sample_rows, "cldice_foreground")

        def fmt(v): return "nan" if np.isnan(v) else f"{v:.6f}"
        with open(os.path.join(args.out_dir, "metrics.txt"), "w", encoding="utf-8") as f:
            f.write(f"mean Dice(all classes)={fmt(mean_dice)}\n")
            f.write(f"mean IoU(all classes)={fmt(mean_iou)}\n")
            f.write(f"mean AP(all classes)={fmt(float(np.nanmean(ap_per_cls)))}\n")
            f.write(f"mean mAP(all classes)={fmt(mean_mAP_all)}\n")
            f.write(f"mean clDice(all classes)={fmt(mean_cldice)}\n")
            f.write(f"mean Dice(foreground)={fmt(mean_dice_fg)}\n")
            f.write(f"mean IoU(foreground)={fmt(mean_iou_fg)}\n")
            f.write(f"mean mAP(foreground)={fmt(mean_mAP_fg)}\n")
            f.write(f"mean clDice(foreground)={fmt(mean_cldice_fg)}\n")
            f.write("Dice per class: "   + ",".join([fmt(x) for x in dice_per_cls])   + "\n")
            f.write("IoU per class: "    + ",".join([fmt(x) for x in iou_per_cls])    + "\n")
            f.write("AP per class: "     + ",".join([fmt(x) for x in ap_per_cls])     + "\n")
            f.write("clDice per class: " + ",".join([fmt(x) for x in cldice_per_cls]) + "\n")

        _write_sample_metrics_csv(
            os.path.join(args.out_dir, "sample_metrics.csv"),
            sample_rows,
            num_classes,
        )

        print(
            f"Done. mean Dice(all classes)={fmt(mean_dice)}, "
            f"mean clDice(all classes)={fmt(mean_cldice)}.\n" 
            f"Saved to {args.out_dir}"
        )
    
    # The samples have no labels.
    else:
        ds = ImgLogDatasetUnlabeled(x_dirs, sample_shape=sample_shape, return_filename=True)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        for i, (xb, fb) in enumerate(dl):
            print("Batch [%d/%d]" % (i+1, len(dl)))
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            pred = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
            for j, fn in enumerate(tqdm(fb, desc="Evaluating")):
                # Load image.
                log_path = os.path.join(x_dirs[0], f"{fn}.npz")
                with np.load(log_path, allow_pickle=True) as z:
                    log_zip = {k: z[k] for k in z.files}
                # Save probability (NF).
                prob_zip_nf = log_zip.copy()
                prob_zip_nf["data"] = prob[j, 1]
                prob_zip_nf["data_unit"] = None
                prob_path = os.path.join(out_prob, f"{fn}-NF.npz")
                ilio.write_npz(prob_path, prob_zip_nf)
                # Save probability (DITF).
                prob_zip_ditf = log_zip.copy()
                prob_zip_ditf["data"] = prob[j, 2]
                prob_zip_ditf["data_unit"] = None
                prob_path = os.path.join(out_prob, f"{fn}-DITF.npz")
                ilio.write_npz(prob_path, prob_zip_ditf)
                # Save predicted mask.
                pred_zip = log_zip.copy()
                pred_zip["data"] = pred[j]
                pred_zip["data_unit"] = None
                pred_path = os.path.join(out_mask, f"{fn}.npz")
                ilio.write_npz(pred_path, pred_zip)
                # Save image.
                fig, ax = plt.subplots(2, 2, figsize=(8, 6.5))
                # Subplot 1: image log.
                ax[0, 0].set_title("Image log")
                ilio.plot_image_log(
                    log=log_zip, 
                    cbar_label="Amplitude", 
                    cmap="afmhot", 
                    vmin=0, vmax=1, 
                    use_ax=ax[0, 0]
                )
                # Subplot 2: probability map (NF).
                ax[0, 1].set_title("NF probability")
                ilio.plot_image_log(
                    log=prob_zip_nf, 
                    cbar_label="Probability", 
                    cmap="jet", 
                    vmin=0, vmax=1, 
                    use_ax=ax[0, 1]
                )
                # Subplot 3: probability map (DITF).
                ax[1, 0].set_title("DITF probability")
                ilio.plot_image_log(
                    log=prob_zip_ditf, 
                    cbar_label="Probability", 
                    cmap="jet", 
                    vmin=0, vmax=1, 
                    use_ax=ax[1, 0]
                )
                # Subplot 4: image log & predicted fracture mask.
                ax[1, 1].set_title("Pred mask")
                ilio.plot_image_log_mask_multiclass(
                    log=log_zip, 
                    mask=pred_zip, 
                    cmap="gray", 
                    class_names=["BG", "NF", "DITF"], 
                    colors=[[0, 0, 0], [255, 0, 0], [0, 255, 0]], 
                    vmin=0, vmax=1, 
                    use_ax=ax[1, 1]
                )
                fig.tight_layout()
                image_path = os.path.join(out_image, f"{fn}.png")
                fig.savefig(image_path)
                plt.close()
                
        print(f"Done. Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
