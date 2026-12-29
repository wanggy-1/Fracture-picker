python eval.py \
  --x_dir        base_dir/dataset/valid/input \
  --y_dir        base_dir/dataset/valid/label \
  --ckpt         base_dir/checkpoints/dinov3.pt \
  --out_dir      base_dir/outputs/eval/valid/dinov3 \
  --sample_shape "256,256" \
  --batch        8 \
  --device       cuda:4 \
  --num_workers  4
