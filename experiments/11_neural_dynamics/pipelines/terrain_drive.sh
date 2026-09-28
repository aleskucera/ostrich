#!/bin/bash
# Driving on terrain (dt 0.02, 100 m heightfields, hard labels only), run on dasenka from the
# ostrich-nerd checkout root:  setsid nohup bash experiments/11_neural_dynamics/pipelines/terrain_drive.sh > pipeline_tdrive.log 2>&1 &
#   data:  4 x 1M keyboard-like driving transitions (10 s, after landing), terrains seed 0-3
#          4 x 1M random-command transitions (2 s, NeRD-style), terrains seed 4-7
#          test: 64 driving trajectories on the unseen terrain seed 100
#   nets:  large MLP on the 50/50 mix (2 seeds), on driving only, on random only; the 30 m
#          terrain net (gridT hard 64k) as a baseline; all evaluated with 10 s rollouts.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD/src:$PWD/third_party/newton
PY=/local/kuceral4/projects/ostrich/.venv/bin/python
E=experiments/11_neural_dynamics
T="--dt 0.02 --k-copies 0 --no-single --sigma-scales 1.0 --terrain-extent 100 --xy-range 20 --batch-worlds 2000"
DRIVE="$T --traj-len 500 --settle-steps 50 --command-mode drive"
IID="$T --traj-len 100 --command-mode iid"
gen() { CUDA_VISIBLE_DEVICES=$1 $PY -u $E/generate.py --out data/tdrive_$2.h5 --num-trajectories $3 --seed $4 --terrain-seed $5 ${@:6} > data/genTD_$2.log 2>&1; }
( gen 0 drive0 2000 60 0 $DRIVE; gen 0 drive1 2000 61 1 $DRIVE; gen 0 iid0 10000 70 4 $IID; gen 0 iid1 10000 71 5 $IID; gen 0 test 64 160 100 $DRIVE ) &
( gen 1 drive2 2000 62 2 $DRIVE; gen 1 drive3 2000 63 3 $DRIVE; gen 1 iid2 10000 72 6 $IID; gen 1 iid3 10000 73 7 $IID ) &
wait
for f in drive0 drive1 drive2 drive3 iid0 iid1 iid2 iid3 test; do [ -f data/tdrive_$f.h5 ] || { echo "missing $f"; exit 1; }; done
CUDA_VISIBLE_DEVICES=0 $PY -u $E/reference_rollouts.py --test data/tdrive_test.h5 --k 0 --out data/tdrive_test_rollouts.npz > data/refTD_rollouts.log 2>&1 &
mkdir -p runs/tdrive/logs runs/tdrive/terrain30-nerd_s0
cp runs/gridT/hard_n64000_s0/model.pt runs/tdrive/terrain30-nerd_s0/
D="data/tdrive_drive0.h5 data/tdrive_drive1.h5 data/tdrive_drive2.h5 data/tdrive_drive3.h5"
I="data/tdrive_iid0.h5 data/tdrive_iid1.h5 data/tdrive_iid2.h5 data/tdrive_iid3.h5"
MIX="data/tdrive_drive0.h5 data/tdrive_drive1.h5 data/tdrive_iid0.h5 data/tdrive_iid1.h5"
LARGE="--encoder 1024,512,256 --head 128 --iterations 100000 --eval-every 10000"
cat > runs_tdrive_cmds.txt <<CMDS
CUDA_VISIBLE_DEVICES=0 $PY -u $E/train.py --train $MIX --test data/tdrive_test.h5 --target hard $LARGE --seed 0 --out runs/tdrive/mix-large_s0 > runs/tdrive/logs/mix-large_s0.log 2>&1
CUDA_VISIBLE_DEVICES=1 $PY -u $E/train.py --train $MIX --test data/tdrive_test.h5 --target hard $LARGE --seed 1 --out runs/tdrive/mix-large_s1 > runs/tdrive/logs/mix-large_s1.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u $E/train.py --train $D --test data/tdrive_test.h5 --target hard $LARGE --seed 0 --out runs/tdrive/drive-large_s0 > runs/tdrive/logs/drive-large_s0.log 2>&1
CUDA_VISIBLE_DEVICES=1 $PY -u $E/train.py --train $I --test data/tdrive_test.h5 --target hard $LARGE --seed 0 --out runs/tdrive/iid-large_s0 > runs/tdrive/logs/iid-large_s0.log 2>&1
CMDS
xargs -P 4 -I{} bash -c "{}" < runs_tdrive_cmds.txt
wait
CUDA_VISIBLE_DEVICES=0 $PY -u $E/eval_models.py runs/tdrive --test data/tdrive_test.h5 --refs data/tdrive_test_rollouts.npz > runs/tdrive/eval.log 2>&1
echo done > runs/tdrive/PIPELINE_DONE
