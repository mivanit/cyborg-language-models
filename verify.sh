# The whole verification of paper.toml in one unattended command.
#
#     bash verify.sh paper.toml
#
# Run it in a tmux window, from a directory where `uv run` finds cyborg_lm. It
# waits for any other cyborg_lm.clm command to end, then:
#
#   1. fetch, tokenize, prepare (shards and token stores already there are
#      kept); stops unless the fingerprints and token hashes that prepare wrote
#      are the ones under [expected] in the TOML
#   2. import, then collect on [verify] train_gpu
#   3. three tracks side by side:
#        A  CPUs       our masks on blocks 0, 31, 32, compared with the paper's
#        B  train_gpu  four published checkpoints, then seven arms trained
#        C  side_gpu   two published checkpoints, the decoder ablation
#      With one GPU named for both, C runs first and B after it.
#   4. report
#
# An arm at batch size 32 peaks near 25 GB of GPU memory, so train_gpu needs
# more than 24 GB; side_gpu needs 18 GB.
#
# Every step writes to its own file under <run>/logs/; the window shows one
# line when a step starts and one when it ends. A step that fails stops only
# what depends on it. Finished training arms and mask blocks are kept, so the
# same command picks up where an interrupted one stopped.

set -u
V=$1

# setting NAME: one value of the TOML as the commands read it, e.g. `setting verify.train_gpu`
setting() {
    uv run python -c '
import sys
from operator import attrgetter
from cyborg_lm.clm.config import PaperConfig
print(attrgetter(sys.argv[2])(PaperConfig.read(sys.argv[1])))' "$V" "$1"
}

R=$(setting run) || exit 1
TRAIN_GPU=$(setting verify.train_gpu) || exit 1
SIDE_GPU=$(setting verify.side_gpu) || exit 1
LOGS=$R/logs
# so that CUDA numbers GPUs as nvidia-smi does
export CUDA_DEVICE_ORDER=PCI_BUS_ID

say() {
    echo "$(date '+%m-%d %H:%M')  $*" | tee -a "$LOGS/status.log"
}

# step NAME COMMAND ARGS...: one cyborg_lm.clm command, its output in logs/NAME.log
step() {
    local name=$1
    shift
    say "start   $name"
    if uv run python -m cyborg_lm.clm "$@" > "$LOGS/$name.log" 2>&1; then
        say "ok      $name"
    else
        say "FAILED  $name   (see $LOGS/$name.log)"
        return 1
    fi
}

mkdir -p "$LOGS"

# Two looks, so the gap between two commands of a chain is not taken for its end.
say "waiting for other cyborg_lm.clm commands to end"
until ! pgrep -f 'cyborg_lm\.clm' > /dev/null && sleep 20 && ! pgrep -f 'cyborg_lm\.clm' > /dev/null; do
    sleep 40
done

step fetch fetch "$V" && step tokenize tokenize "$V" && step prepare prepare "$V" || exit 1

fingerprints="$(setting expected.census_fp) $(setting expected.fit_fp) $(setting expected.eval_fp)" || exit 1
hashes=$(setting expected.token_hashes | grep -o '[0-9a-f]\{16,\}') || { say "no token hashes under [expected] in $V"; exit 1; }
for value in $fingerprints $hashes; do
    if ! grep -q "$value" "$R/data.json"; then
        say "STOP: $value is not in $R/data.json: our windows are not the paper's"
        exit 1
    fi
done
say "fingerprints and token hashes are the paper's"

step import import "$V" || exit 1

(
    step A-masks masks "$V" 0 31 32 && step A-compare compare "$V"
) &

track_b() {
    export CUDA_VISIBLE_DEVICES=$TRAIN_GPU
    step B-evaluate-pair-mlp-alone evaluate "$V" pair-mlp-alone none
    step B-evaluate-pair-mlp-oracle evaluate "$V" pair-mlp-oracle none
    step B-evaluate-pair-mlp-programs-extras evaluate "$V" pair-mlp-programs-extras original
    step B-evaluate-token-map-programs-extras evaluate "$V" token-map-programs-extras original
    for arm in pair-mlp-programs-extras pair-mlp-alone pair-mlp-oracle token-map-programs-extras token-map-alone pair-mlp-shuffled-extras pair-mlp-random-tokens; do
        step "B-train-$arm" train "$V" "$arm"
    done
}

track_c() {
    export CUDA_VISIBLE_DEVICES=$SIDE_GPU
    step C-evaluate-token-map-alone evaluate "$V" token-map-alone none
    step C-evaluate-token-map-oracle evaluate "$V" token-map-oracle none
    step C-ablate ablate "$V"
}

# Training and the ablation read the activations, so collect comes before both GPU tracks.
if CUDA_VISIBLE_DEVICES=$TRAIN_GPU step collect collect "$V"; then
    if [ "$TRAIN_GPU" = "$SIDE_GPU" ]; then
        # one GPU cannot hold a training arm and the ablation together
        (track_c; track_b) &
    else
        (track_b) &
        (track_c) &
    fi
fi

wait
step report report "$V"
say "done: $R/report.md, steps in $LOGS/status.log"
