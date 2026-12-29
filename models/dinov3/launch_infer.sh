python infer.py \
  --input_path   base_dir/dataset/atv/borehole_a.npz \
  --ckpt_path    base_dir/checkpoints/dinov3.pt \
  --out_dir      base_dir/outputs/fracpick/borehole_a/dinov3 \
  --sample_shape "256,256" \
  --batch_size   64 \
  --overlap_ratio 0.2 \
  --save_vis \
  --device cuda:2
