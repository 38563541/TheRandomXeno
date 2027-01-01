# 0101d settings (sourced by run_0101d.sh and fingerprint.sh)
BASE="--dataset ssv2small --split 3 --scratch local --zip_from_disk --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
REC_ARGS="--reseed_after_init --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000 --norm_meanstd --query_aug --query_aug_no_flip --train_no_flip --val_every 1000 --val_tasks 2000"
OURS="--delayed_agg --temp_set 2 --dagg_distance cos_temp"
method(){ # code shot -> flags
  case $1 in M) echo "$OURS --dagg_video_mean";; O) [ $2 = 5 ] && echo "$OURS --dagg_pool position_mean" || echo "$OURS";; T) echo "--temp_set 2 3 --trx_cos_temp";; G) echo "$OURS --dagg_support_mean";; esac; }
