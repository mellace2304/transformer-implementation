# Transformer from Scratch (NumPy)

An encoder-decoder Transformer built from scratch in NumPy, as an extension of the neural network lab. The full technical reference is [`docs/plan.md`](docs/plan.md); the paper and presentation outline is [`docs/outline.md`](docs/outline.md). Stuck or not sure where to begin? See [`docs/hints.md`](docs/hints.md).

## Layout

```
Transformer Petition/
├── README.md                 ← you are here: layout + build order
├── info.md                   project description
├── docs/
│   ├── plan.md               technical reference (math, shapes, backprop, milestones)
│   └── outline.md            paper + presentation outline
├── report/
│   └── Report.tex            the paper (section skeleton)
├── nn_lab/                   original neural network lab (unchanged)
│   ├── Model.py, NN_Helpers.py, Preprocess.py, Train.py, Test.py
├── data/                     raw data (put Tiny Shakespeare input.txt here)
├── transformer/              the package you build
│   ├── functional.py         Part 1  softmax, log_softmax, gelu, masks
│   ├── layers/
│   │   ├── module.py         Part 1  Module base class (shared interface)
│   │   ├── linear.py         Part 1  Linear
│   │   ├── layernorm.py      Part 1  LayerNorm
│   │   ├── dropout.py        Part 1  Dropout
│   │   ├── embedding.py      Part 2  TokenEmbedding, PositionalEncoding
│   │   ├── attention.py      Part 3  ScaledDotProductAttention, MultiHeadAttention
│   │   └── feedforward.py    Part 4  PositionwiseFeedForward
│   ├── model/
│   │   ├── blocks.py         Part 5  EncoderLayer, DecoderLayer
│   │   └── transformer.py    Part 6  Encoder, Decoder, Transformer
│   ├── training/
│   │   ├── loss.py           Part 6  CrossEntropyLoss
│   │   └── optim.py          Part 7  SGD, Adam, NoamSchedule, clip_grad_norm
│   ├── data/
│   │   ├── tokenizer.py      Part 7  CharTokenizer
│   │   └── datasets.py       Part 7  ReversalDataset, ShakespeareDataset, make_batches
│   └── utils/
│       └── gradcheck.py      Part 1  numerical_gradient, check_module
└── scripts/                  run from the project root with `python -m scripts.<name>`
    ├── gradcheck.py          one check function per part
    ├── train.py              Part 7  training loop
    └── evaluate.py           Part 8  metrics, samples, attention plots
```

## Build order

Work through one part at a time. A part is done when its check in `scripts/gradcheck.py` passes. Each file's docstring names its `docs/plan.md` section.

| Part | Files | Done when | plan.md |
|---|---|---|---|
| 1. Foundations ✅ | `functional.py` ✅, `linear.py` ✅, `layernorm.py` ✅, `dropout.py` ✅ (`module.py` and `utils/gradcheck.py` are pre-built) | `check_part1_foundations` passes | §3, §4.6, §4.8, §4.10, §5 |
| 2. Embeddings ✅ | `layers/embedding.py` | `check_part2_embeddings` passes; PE heatmap looks right | §4.2, §4.3 |
| 3. Attention ✅ | `layers/attention.py` | `check_part3_attention` passes (masked, self, cross) | §4.4–§4.6 |
| 4. Feed-forward ✅ | `layers/feedforward.py` | `check_part4_feedforward` passes | §4.7 |
| 5. Blocks ✅ | `model/blocks.py` | `check_part5_blocks` passes | §4.9, §4.11 |
| 6. Full model ✅ | `model/transformer.py`, `training/loss.py` | `check_part6_full_model` passes | §4.12, §4.13 |
| 7. Training ✅ | `training/optim.py`, `data/*`, `scripts/train.py` | overfits one batch, then solves reversal | §4.1, §4.14, §7 |
| 8. Experiments | `scripts/evaluate.py` | Shakespeare samples, ablations, figures | §4.15, §8 |

## Running

Python 3.12 or 3.13 has NumPy installed on this machine (the default `python`, 3.14, does not):

```
py -3.13 -m scripts.gradcheck
py -3.13 -m scripts.train
py -3.13 -m scripts.evaluate
```

The lab scripts read `train.csv` / `test.csv` from the working directory, so run them from inside `nn_lab/`.
