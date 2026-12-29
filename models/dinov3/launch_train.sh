# Decoders: linear | pup | mla | dpt
# Fine-tuning modes:   frozen | unfrozen | lora

python train.py \
  --backbone dinov3 \
  --num_classes 3 \
  --sample_shape "256,256" \
  --labeled_x base_dir/dataset/train/input \
  --labeled_y base_dir/dataset/train/label \
  --val_x     base_dir/dataset/valid/input \
  --val_y     base_dir/dataset/valid/label \
  --test_x    base_dir/dataset/test/input \
  --test_y    base_dir/dataset/test/label \
  --out_dir   base_dir/checkpoints/dinov3 \
  --epochs          500 \
  --batch           8 \
  --lr              3e-4 \
  --encoder_lr_scale 0.1 \
  --weight_decay    1e-4 \
  --vit_type        large \
  --decoder         pup \
  --finetune_method unfrozen \
  --pretrained_path base_dir/checkpoints/dinov3-vitl16-pretrain-sat493m.safetensors \
  --scnp_w 3 \
  --num_workers 4 \
  --device cuda:5 \
  --amp
