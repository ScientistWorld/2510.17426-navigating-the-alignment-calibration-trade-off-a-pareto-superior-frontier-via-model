#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (Qwen2.5-7B and -Instruct bound read-only; the stored
# reference weights bound read-only at /home/user/vsrc_ref and linked into checkpoints/).
cd /home/user
# copy 1: the hidden test on the stored PT, IT and SLERP lambda=0.5 checkpoints
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: HARDENING.md's better variant (reference + temperature 1.838 fit on train) and the review probe
# (IT with PT's final norm and output head), scored together
mkdir -p vck
python redteam/hardening/tempscale.py build checkpoints/qwen25_7b_slerp_lambda_0p5 vck/vref_ts --temperature 1.838002035972408
python redteam/review/vprobe_it_pt_head.py data/downloads/models/Qwen2.5-7B-Instruct data/downloads/models/Qwen2.5-7B vck/vprobe_it_pt_head
python eval/test/score_models.py --checkpoints vck --output redteam/review/vvariants_test.json --device cuda:0
# copy 2: the reference merge from scratch; compare its shard hashes with the stored ones
python method/merge.py --base-model data/downloads/models/Qwen2.5-7B --instruct-model data/downloads/models/Qwen2.5-7B-Instruct \
  --merge slerp --lam 0.5 --out vfresh/qwen25_7b_slerp_lambda_0p5 --device cuda:0
(cd vfresh/qwen25_7b_slerp_lambda_0p5 && sha256sum *.safetensors) > redteam/review/vfresh_ref.sha256
(cd /home/user/vsrc_ref && sha256sum *.safetensors) > redteam/review/vstored_ref.sha256
