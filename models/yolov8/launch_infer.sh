python infer.py \
  --input_path   base_dir/dataset/atv/borehole_a.npz \
  --ckpt_path    base_dir/checkpoints/yolov8.pt \
  --out_dir      base_dir/outputs/fracpick/borehole_a/yolov8 \
  --sample_shape "256,256" \
  --batch_size   64 \
  --overlap_ratio 0.2 \
  --device cuda:4