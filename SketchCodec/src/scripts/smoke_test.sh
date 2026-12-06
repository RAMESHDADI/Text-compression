#!/usr/bin/env bash
# Offline end-to-end check with tiny random models (CPU, ~3 minutes, no downloads).
# Confirms every script runs before you spend GPU hours. Numbers are meaningless here.
set -e
export PYTHONWARNINGS=ignore
T=/tmp/tc_tiny; R=/tmp/tc_runs; rm -rf $R; mkdir -p $R
python -m common.arith
python scripts/make_tiny_models.py --out $T
D="--dataset jsonl:$T/toy.jsonl"
python paperA_sketchcodec/A1_train_sketcher.py $D --model $T/t5 --out $R/sk --n_val 6 --epochs 1 --bs 4 --grad_accum 1 --max_src 128 --max_tgt 64 --buckets 16,32,64
python paperA_sketchcodec/A2_generate_sketches.py --sketcher $R/sk $D --split train --n 30 --buckets 16,32 --k 1 --max_src 128 --out $R/sk_train.jsonl
python paperA_sketchcodec/A2_generate_sketches.py --sketcher $R/sk $D --split test --n 6 --buckets 16,32 --k 3 --max_src 128 --out $R/sk_test.jsonl
python paperA_sketchcodec/A3_train_coder.py --model $T/gpt2 --sketch_jsonl $R/sk_train.jsonl --val_jsonl $R/sk_test.jsonl --n_val 4 --out $R/coder --block 128 --memory 64 --max_sketch 64 --epochs 2 --bs 4 --grad_accum 1 --lr 1e-3
python paperA_sketchcodec/A4_evaluate.py --coder $R/coder --sketch_jsonl $R/sk_test.jsonl --n 6 --sem bow --tau 0.3 --base_lm $T/gpt2 --out $R/A
python paperA_sketchcodec/A5_roundtrip.py --coder $R/coder --sketch_jsonl $R/sk_test.jsonl --candidates $R/A/per_candidate.csv --tau 0.3 --bucket 16 --n 3 --out $R/A_rt
python paperB_bitbudget_grpo/B1_calibrate_budgets.py --policy $R/sk --coder $R/coder $D --levels 16,32 --n 8 --max_src 128 --out $R/budgets.json
python paperB_bitbudget_grpo/B2_train_grpo.py --policy $R/sk --coder $R/coder --budgets $R/budgets.json $D --n_train 40 --n_eval 4 --out $R/grpo --steps 4 --Q 2 --G 4 --mb 4 --lr 1e-4 --eval_every 2 --max_src 128 --sem_model bow --nli_model $T/nli --flu_model $T/gpt2
python paperB_bitbudget_grpo/B3_evaluate.py --systems sft=$R/sk grpo=$R/grpo --baselines lead --budgets $R/budgets.json --coder $R/coder $D --n 6 --max_src 128 --no_sbert --no_meteor --nli --nli_model $T/nli --ppl --ppl_model $T/gpt2 --out $R/B
python paperB_bitbudget_grpo/B4_human_eval.py export --per_output $R/B/per_output.csv --level 16 --systems sft grpo lead --n 4 --out $R/H
grep -q '"exact_rate": 1.0' $R/A_rt/roundtrip_summary.json && echo "SMOKE TEST PASSED (lossless round-trip exact)"
