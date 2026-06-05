# policy serving
cd /home/hzy/openpi
export CUDA_VISIBLE_DEVICES=0
uv run scripts/serve_policy.py --env LIBERO

# evaluation
cd /home/hzy/openpi
export CUDA_VISIBLE_DEVICES=1
source examples/libero/.venv/bin/activate
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero

python examples/libero/main.py \
  --args.host 127.0.0.1 \
  --args.port 8000 \
  --args.task-suite-name libero_spatial \
  --args.num-trials-per-task 10 \
  --args.max-tasks 10 \
  --args.use-swin-jscc \
  --args.swin-jscc-repo-path /home/hzy/swinjscc \
  --args.swin-jscc-checkpoint-path /home/hzy/swinjscc/checkpoints/SwinJSCC_w_SA_AWGN_HRimage_snr_psnr_C96.model \
  --args.swin-jscc-model SwinJSCC_w/_SA \
  --args.swin-jscc-model-size base \
  --args.swin-jscc-channel-type awgn \
  --args.swin-jscc-rate-c 96 \
  --args.swin-jscc-device cuda:0 \
  --args.swin-jscc-apply-to-wrist \
  --args.swin-jscc-snr-sweep-db 0