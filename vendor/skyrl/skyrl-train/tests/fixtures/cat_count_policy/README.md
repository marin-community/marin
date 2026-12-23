# CatCount CPU starting policy

The CPU canary pretrains its 529,792-parameter starting policy locally with the
checked-in CatCount recipe. The session fixture uses a temporary directory
and a separate CPU process so its random seed and thread settings stay local
to pretraining.

Nightly checks normal/reversed pairs on seeds 0 and 1 and asynchronous resume,
staleness and optimizer updates. At some resumed evaluation the mean train and
held-out reward must be at least 0.65 and at least 0.3 above its initial value.
The resume run uses 100 steps.

Regenerate from `vendor/skyrl` in the frozen CPU environment:

```bash
uv sync --frozen --group dev --extra cpu --extra telemetry
uv run --frozen python skyrl-train/examples/cat_count/cpu_canary.py \
  --out /tmp/cat-count-policy --steps 3000 --lr 3e-4 \
  --width 128 --layers 2 --seed 0
sha256sum /tmp/cat-count-policy/model.safetensors
```

Pretraining uses one CPU thread, counts other words and teaches `cat` only at
N=1. Training and distillation check the resulting policy through their
learning and held-out reward assertions.

## On-policy distillation

`tests/cpu/test_cat_count_cpu_opd.py` trains the same policy with single-teacher OPD
instead of RL. The teacher is `examples/cat_count/synthetic_teacher.py`, a program
served as an `openai_compatible` teacher. It knows the answer and gives each student
token log 0.95 if the answer is still on track; a wrong token gets the remaining 0.05
spread over the rest of the vocabulary (about 0.0014 here), plus Gaussian
noise. Training uses only the teacher signal (`reward_mode=replace`); the CatCount
reward is only evaluated. PR CI runs 20 steps and requires a greedy train and held-out
score of at least 0.9, one teacher, and teacher-scored tokens on every step. Nightly
checks that a flipped teacher makes both scores fall on seeds 0 and 1.

Run it by hand on a local policy directory, with any teacher noise:

```bash
PYTHONPATH=skyrl-train:skyrl-gym uv run --frozen --no-sync python -m tests.cpu.tiny_training.cat_count_opd \
  --model /tmp/cat-count-policy --root /tmp/cat-count-opd --steps 20 --jitter 0.5 --error-rate 0.1
```

### Multiple teachers (MOPD)

The same test file runs MOPD with a `cat` expert and a `dog` expert. Every count
has one row per word, and each row's `teacher_route` is its word, so the two
experts score different rows of every batch. The CatCount reward reads the
row's word from `extra_info.word`. Each expert teaches its own word whatever
the prompt asks, so a row routed to the wrong expert learns the wrong word.

The policy already counts dogs from pretraining, so on CPU only the cat route
has to learn. PR CI runs 30 steps and requires greedy train and held-out scores
of at least 0.9 for both words, two teachers, and rows on both routes on every
step. Nightly swaps the routes and requires both words to fall below 0.5.

```bash
PYTHONPATH=skyrl-train:skyrl-gym uv run --frozen --no-sync python -m tests.cpu.tiny_training.cat_count_opd \
  --model /tmp/cat-count-policy --root /tmp/cat-count-mopd --steps 30 --jitter 0.5 --words cat dog [--swap-routes]
```
