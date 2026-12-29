python infer.py \
  --input_path   base_dir/dataset/atv/borehole_a.npz \
  --ckpt_path    base_dir/checkpoints/unet.pt \
  --out_dir      base_dir/outputs/fracpick/borehole_a/unet \
  --sample_shape "256, 256" \
  --batch_size 128 \
  --overlap_ratio 0.2 \
  --device cuda:0
