# PhonoGender

**Learning German grammatical gender from sound with lightweight, explainable Transformers.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Neural%20Networks-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Research%20Notebook-F37626?logo=jupyter&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Model%20Export-005CED?logo=onnx&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20in%20progress-orange)

PhonoGender investigates whether German grammatical gender can be inferred from the **sound structure of a noun**, without providing its spelling, definition or semantic context to the neural network.

The project combines computational phonology, parameter-efficient neural networks and explainable AI. A small Transformer encoder is trained from scratch on phonological sequences, with statistical baselines and controlled experiments to establish whether its complexity is justified. The trained reference model has been exported for browser inference.

> **Research status:** The full 44-run grid, interpretation cells, and ONNX export have completed locally. The static inference site in `site/` now contains the exported model assets. It has not been published to GitHub Pages.

## Table of contents

- [Problem formulation](#problem-formulation)
- [Research objectives](#research-objectives)
- [Architecture](#architecture)
- [Reference model size and memory](#reference-model-size-and-memory)
- [Phonological tokenization](#phonological-tokenization)
- [Dataset and evaluation protocol](#dataset-and-evaluation-protocol)
- [Experiments](#experiments)
- [Explainability](#explainability)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Model export and deployment](#model-export-and-deployment)
- [Results and reproducibility](#results-and-reproducibility)
- [Limitations](#limitations)
- [References](#references)
- [Licensing and attribution](#licensing-and-attribution)

## Problem formulation

Given a German noun, predict its nominative singular definite article:

| Label | Grammatical gender | Article | Example |
|:-----:|--------------------|:-------:|---------|
| 0 | Masculine | `der` | Baum |
| 1 | Feminine | `die` | Zeitung |
| 2 | Neuter | `das` | Haus |

Let $x=(t_1,\ldots,t_L)$ denote a sequence of phonological tokens and $y\in\{0,1,2\}$ the grammatical gender. The objective is to learn a conditional distribution $p_\theta(y\mid x)$.

The primary model receives **only phonological token IDs**. Written forms are retained for dataset auditing, grapheme-to-phoneme conversion and a separate character-based control experiment. This is a discriminative classification problem, not a language-generation task.

## Research objectives

1. **Phonological predictability:** How accurately can German gender be predicted using only spelling-derived sound representations?
2. **Representation efficiency:** How do phonological and orthographic inputs compare under the same encoder architecture and comparable parameter budgets?
3. **Articulatory inductive bias:** Can structured phonetic features improve generalization over learned token embeddings?
4. **Positional information:** Does encoding distance from the end of a word improve prediction of suffix-related gender cues?
5. **Model efficiency:** What is the smallest Transformer that offers a useful accuracy–complexity trade-off?
6. **Interpretability:** Which sounds, positions and contextual representations influence predictions, and do they correspond to known linguistic regularities?

These questions are hypotheses to evaluate, not assumptions about the final results.

## Architecture

```mermaid
flowchart TD
    A[German noun] --> B[Phonemizer / eSpeak NG]
    B --> C[IPA sound tokens]
    C --> D[Token IDs and boundary markers]
    D --> E[Learned or articulatory embeddings]
    E --> F[Positional encoding]
    F --> G[Transformer encoder blocks]
    G --> H[Masked mean pooling]
    H --> I[Linear classifier]
    I --> J[Softmax / temperature scaling]
    J --> K[der / die / das]
    G -.-> L[Attention and contextual representations]
    I -.-> M[Logit decomposition and masking analysis]
```

The encoder is implemented explicitly in PyTorch using query, key and value projections, scaled dot-product multi-head self-attention, residual connections, layer normalization and a feed-forward network. It does not depend on a pretrained language model or a prebuilt Transformer encoder.

### Reference configuration

| Component | Configuration |
|-----------|---------------|
| Input | IPA sound units, stress and boundary tokens |
| Embedding dimension | 16 |
| Attention heads | 2 |
| Encoder blocks | 2 |
| Feed-forward dimension | 32 |
| Positional encoding | End-relative sinusoidal |
| Activation | GELU |
| Dropout | 0.1 |
| Pooling | Masked mean, including BOS and EOS |
| Output | 3 logits |
| Maximum sequence length | 96 tokens, including boundaries |
| Training objective | Multiclass cross-entropy |

For an input representation $X$, each attention head computes:

$$
Q=XW_Q+b_Q,\quad K=XW_K+b_K,\quad V=XW_V+b_V
$$

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V
$$

Here, $M$ masks padding keys and $d_h$ is the dimension of an attention head. The pooled representation is mapped to three class logits using a linear layer.

For a learned vocabulary of size $V$, embedding width $d$, feed-forward width $f$ and $N$ encoder blocks, the implemented learned-embedding model has

$$
P=Vd+N(4d^2+2df+9d+f)+3d+3
$$

trainable parameters. For the executed reference run, $V=67$, so the reference architecture contains **5,571 trainable parameters** and **22,284 bytes**, approximately **21.76 KiB**, of raw FP32 parameter storage. The exact result is recorded in [`outputs/full/neural_results.csv`](outputs/full/neural_results.csv).

### Reference model size and memory

The reference model uses two 16-dimensional Transformer encoder blocks, two attention heads, a feed-forward width of 32 and a three-class classifier.

| Component | Parameters | FP32 storage |
|-----------|-----------:|-------------:|
| Token embedding, $67 \times 16$ | 1,072 | 4,288 bytes |
| Encoder block 1 | 2,224 | 8,896 bytes |
| Encoder block 2 | 2,224 | 8,896 bytes |
| Final classifier, $16 \times 3 + 3$ | 51 | 204 bytes |
| **Total** | **5,571** | **22,284 bytes, approximately 21.76 KiB** |

The saved PyTorch checkpoint [`weights.pt`](outputs/full/runs/c3288715f81a6fa986d2/weights.pt) is **32,506 bytes**, approximately **31.74 KiB**. This includes serialization metadata in addition to the tensor data.

During training, the model also needs gradients and AdamW optimizer states. Assuming FP32 storage for all of them:

| Training memory item | Approximate storage |
|----------------------|--------------------:|
| Model weights | 22,284 bytes |
| Gradients | 22,284 bytes |
| AdamW first-moment state | 22,284 bytes |
| AdamW second-moment state | 22,284 bytes |
| **Weights, gradients and optimizer state** | **89,136 bytes, approximately 87.05 KiB** |

This estimate excludes temporary CUDA allocations, activations and framework overhead. With the notebook maximum batch size of 128, maximum sequence length of 96 and hidden width of 16, one FP32 hidden-state tensor requires:

```text
128 × 96 × 16 × 4 = 786,432 bytes, approximately 768 KiB
```

Additional memory is used for Q, K and V projections, attention results, residual states, LayerNorm, feed-forward activations and CUDA workspaces. Padding is dynamic, so actual activation memory depends on the longest sequence in each batch. The feature matrix used by articulatory and hybrid variants is a non-trainable buffer and is not included in the learned reference model parameter count.

## Phonological tokenization

The tokenizer uses [Phonemizer](https://github.com/bootphon/phonemizer) with the eSpeak NG backend to produce IPA sound units. Engine-provided phone boundaries, vowel length and stress are preserved rather than splitting IPA into individual Unicode characters.

```text
German noun → grapheme-to-phoneme conversion → IPA units → token IDs
```

For illustration, `Zeitung` may be represented as `[BOS, ˈ, t͡s, aɪ̯, t, ʊ, ŋ, EOS]`. Actual token boundaries and symbols depend on the recorded backend version; the notebook derives them programmatically.

The vocabulary is constructed independently from each training partition. Reserved symbols are `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>` and `<MASK>`.

### Embedding variants

| Representation | Construction |
|----------------|--------------|
| Character | Learned embeddings of written characters (control) |
| Phonological | Learned embeddings of engine-defined IPA units |
| Articulatory | PanPhon features projected into the model dimension |
| Hybrid | Sum of learned phonological embeddings and projected articulatory features |

[PanPhon](https://github.com/dmort27/panphon) provides numerical articulatory features such as voicing, nasality, vowel height and rounding. For tokens containing multiple PanPhon segments, the notebook concatenates first and last segment features and a scaled segment count, with additional indicator channels for special tokens, stress and unsupported units. This aggregation is a project-specific design choice.

### End-relative positions

German gender cues frequently appear near noun endings. Instead of counting positions exclusively from the beginning of a sequence, the reference model counts backwards from EOS. The sinusoidal encoding therefore provides a suffix-oriented inductive bias without introducing additional trainable parameters. Forward and no-position controls test whether this choice actually helps.

## Dataset and evaluation protocol

The primary source is the [German Nouns dataset](https://github.com/gambolputty/german-nouns), derived from German Wiktionary. The notebook downloads the full upstream CSV on first execution, records its SHA-256 checksum and caches the phonological transcriptions locally. No demonstration or synthetic training corpus is used.

Preprocessing excludes nonalphabetic lemmas, unsupported gender labels, ambiguous spellings, conflicting sound forms, invalid transcriptions and sequences exceeding the configured length. Where the source schema supports it, noun and singular-form filters are also applied. The final corpus size is determined by these filters and reported at runtime.

### Leakage-aware splitting

German compounds can share substantial linguistic structure. For example, `Haus`, `Wohnhaus` and `Krankenhaus` may allow a model to memorize a shared head rather than generalize independently.

| Split | Grouping strategy |
|-------|-------------------|
| `sound_key` | Identical stress-independent engine sound forms remain in the same partition. |
| `head_group` | Connected groups combine identical sound forms with a heuristic compound-head proxy derived from known noun suffixes. |

Both strategies use approximately 80% / 10% / 10% **of groups** for training, validation and testing. The resulting sample proportions may differ. The splits are fixed across model variants and training seeds; the test set is not used for early stopping or calibration. The compound-head proxy is a heuristic, not a validated morphological parser.

## Experiments

### Statistical baselines

- Majority-class prediction using the training class distribution.
- Smoothed suffix classifier using up to six final tokens.
- Logistic regression on token unigrams, bigrams, trigrams and suffix features.

The suffix and n-gram baselines are evaluated on both characters and phonological tokens.

### Transformer variants

| Configuration | Representation / modification | Width | Heads | Layers | FF width |
|---------------|-------------------------------|------:|------:|-------:|---------:|
| `reference` | Phonological, end-relative positions | 16 | 2 | 2 | 32 |
| `character` | Orthographic control | 16 | 2 | 2 | 32 |
| `no_stress` | Stress markers removed | 16 | 2 | 2 | 32 |
| `forward` | Forward positional encoding | 16 | 2 | 2 | 32 |
| `no_position` | No positional encoding | 16 | 2 | 2 | 32 |
| `articulatory` | PanPhon projection | 16 | 2 | 2 | 32 |
| `hybrid` | Learned + articulatory embeddings | 16 | 2 | 2 | 32 |
| `nano` | Minimum-capacity encoder | 8 | 1 | 1 | 16 |
| `micro` | Single-layer encoder | 16 | 2 | 1 | 32 |
| `small` | Wider encoder | 32 | 4 | 2 | 64 |
| `medium` | Highest-capacity configuration | 64 | 4 | 2 | 128 |

The default experiment grid comprises **11 configurations × 2 splits × 2 seeds = 44 neural training runs**, in addition to the statistical baselines.

### Training defaults

| Hyperparameter | Value |
|----------------|------:|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Batch size | 128 |
| Maximum epochs per run | 128 |
| Early stopping patience | 16 |
| Token masking probability | 0.05 |
| Gradient norm clipping | 1.0 |
| Initialization seeds | 42, 43 |
| Split seed | 42 |

Models are trained from random initialization. Checkpoint selection uses validation cross-entropy, and temperature scaling is fitted on validation logits. Completed runs are cached and reused when the experiment identifiers match.

### Execution speed

The notebook preserves the full grid, data, batch size and training limits while reducing overhead:

- PyTorch scaled dot-product attention handles ordinary training and prediction. The explicit attention calculation remains available for inspection and ONNX export.
- Tokenized datasets are built once per split and input column, then reused across seeds. Shuffling and model initialization still use each run's seed.
- CUDA is required at startup. The notebook stops before corpus processing if its selected kernel cannot see an NVIDIA GPU. Each run also checks that the model parameters are on CUDA.
- Training is divided into named functions for an epoch, validation, checkpoint selection, final evaluation and artifact writing. The GPU loss sum is transferred to the CPU once per epoch rather than once per batch.

The earlier optimized-attention benchmark measured 7.73 ms versus 8.50 ms for explicit attention on CPU; it is not a measured end-to-end GPU speedup. A host-level check confirmed an NVIDIA GeForce RTX 4050 Laptop GPU and successfully ran training steps of this notebook's model on CUDA. In Jupyter, verify that the startup line says `Training device: cuda` and names the GPU. Optimized kernels can cause small floating-point differences, so the new implementation has a distinct run ID and does not mix its results with earlier checkpoints.

## Explainability

The notebook provides complementary approaches to inspecting the model:

| Method | Purpose |
|--------|---------|
| Attention heatmaps | Inspect token-to-token attention in each head and layer. |
| Masking sensitivity | Measure changes in class logits after replacing individual tokens with `<MASK>`. |
| Exact logit decomposition | Decompose the classifier output into contributions from contextual token states. |
| Counterfactual sound sequences | Examine predictions under controlled phonological substitutions. |
| Embedding similarity | Inspect cosine similarity between learned token embeddings. |
| Linguistic probes | Compare predicted and observed gender associations for selected sound endings. |
| Positional attribution audit | Measure masking sensitivity relative to the end of held-out nouns. |

For contextual token representations $h_i$, mean pooling and a linear classifier give the exact decomposition

$$
z_c=b_c+\frac{1}{L}\sum_{i=1}^{L}w_c^\top h_i.
$$

The notebook verifies the equality numerically. These contributions describe the final classification stage, not independent causal effects of the original sounds: self-attention has already mixed information between tokens. Likewise, attention weights should not be interpreted as causal explanations in isolation.

## Getting started

### Notebook organization

The notebook is divided into short code cells with explanations before each stage. The path is: settings and CUDA check → source audit → pronunciation cache → leakage-aware splits → token and feature encoding → model construction → baselines → full experiment grid → interpretation → ONNX export. Run cells in order because later stages use data and functions created earlier. Training functions separate epoch updates, validation, checkpoint selection, calibration, evaluation, and artifact writing.

### Prerequisites

- Python 3.10+ recommended.
- Ubuntu/Linux with eSpeak NG and its shared library.
- Internet access for the initial dependency installation and corpus download.
- NVIDIA GPU with a working CUDA driver. This notebook requires CUDA for training.

### Installation

Open `PhonoGender.ipynb` from the repository root, then install the dependencies:

```bash
sudo apt update
sudo apt install -y espeak-ng libespeak-ng1 python3-venv

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch numpy pandas scipy scikit-learn matplotlib \
    jupyterlab ipykernel phonemizer panphon tqdm onnx onnxruntime

jupyter lab PhonoGender.ipynb
```

Install the PyTorch build appropriate for your platform and NVIDIA driver using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The first notebook cell must report `Training device: cuda`; otherwise it stops with a kernel-access error.

### Running the research notebook

1. Select the Python kernel associated with `.venv`.
2. Open `PhonoGender.ipynb` from the repository root.
3. Execute all cells in order. The first run downloads and processes the full corpus.
4. Inspect the reported label distributions, rejected entries and group sizes before interpreting results.
5. Review the generated experiment tables, plots and exported model artifacts in `outputs/full/`.

If automatic download fails, obtain the source CSV from the upstream repository and place it at `data/nouns.csv`. Confirm its schema and retain the exact snapshot for reproducibility.

### Running a subset of experiments

The default configuration runs the entire research grid. To develop or debug the pipeline without changing the dataset, set `SEEDS` in the initial configuration cell and edit `RUN_MODELS` and `RUN_SPLITS` in the experiment runner:

```python
# Initial configuration cell
SEEDS = [42]

# Experiment runner (section 7)
RUN_MODELS = ['reference']
RUN_SPLITS = ['sound_key']
```

This still trains on the full retained corpus for that split. Keep `reference`, `sound_key` and the first configured seed available when running the downstream analysis and export sections. Restore the complete experiment grid for the final comparative study. Previously completed runs can be reused; interrupted individual training runs restart from the beginning.

### Inspecting predictions

After training and loading the reference checkpoint in the results section, use the notebook's inspection functions:

```python
result = inspect_sound(word='Geschwindigkeit', plots=True)
print(dict(zip(ARTICLES, result['probabilities'])))

# Bypass grapheme-to-phoneme conversion and supply sound tokens directly.
phones = phonemize_word('Zeitung')
result = inspect_sound(phones=phones, plots=True)

# Compare the effect of replacing the final sound.
display(counterfactuals('Zeitung'))
```

No hard-coded predictions are supplied. These examples use your locally trained model.

## Repository structure

The repository separates source documentation, executable research code, input data, cached intermediate representations and generated experiment artifacts. The notebook is the main source of the research pipeline. Most files below are generated or downloaded and should not be edited manually.

```text
PhonoGender/
├── README.md
├── PhonoGender.ipynb
├── site/                          # Static browser inference interface
│   ├── index.html
│   ├── styles.css
│   ├── app.mjs
│   ├── core.mjs
│   ├── model-trace.mjs
│   ├── layer-view.mjs
│   ├── embedding-space.mjs
│   └── assets/                    # Browser copies of exported model assets
│       ├── model.onnx
│       ├── model.json
│       ├── pronunciations.json
│       └── DATA_ATTRIBUTION.txt
├── data/                          # Downloaded corpus and tokenizer cache
│   ├── nouns.csv
│   └── phones-<cache-id>.json
└── outputs/
    └── full/
        ├── corpus.csv
        ├── ambiguous_spellings.csv
        ├── ambiguous_sound_forms.csv
        ├── rejected_pronunciations_or_lengths.csv
        ├── sound_key-{train,val,test}.csv
        ├── head_group-{train,val,test}.csv
        ├── baselines.csv
        ├── neural_results.csv
        ├── summary.csv
        ├── attribution_audit.csv
        ├── suffix_probes.csv
        ├── *.png
        ├── runs/
        │   └── <run-id>/
        │       ├── config.json
        │       ├── weights.pt
        │       ├── history.csv
        │       ├── result.json
        │       └── test_predictions.csv
        └── export/
            ├── model.pt
            ├── model.onnx
            ├── model.json
            ├── manifest.json
            ├── golden.json
            ├── pronunciations.json
            ├── DATA_ATTRIBUTION.txt
            └── deployment_metrics.json
```

### File and directory descriptions

| Path | Nature and purpose |
|------|--------------------|
| `README.md` | Human-readable project documentation covering the research question, model, data, experiments, reproducibility and deployment artifacts. |
| `PhonoGender.ipynb` | Executable Jupyter research notebook. It downloads and prepares the corpus, creates phonological representations, defines the models, trains and evaluates runs, performs explainability analyses and exports the reference model. |
| `site/` | Static browser inference interface and copied export assets. It contains no training code. |
| `requirements.txt` | Python package requirements for running the notebook. The system package `espeak-ng` is also required by the phonemizer backend. |
| `data/nouns.csv` | Downloaded source noun dataset used as the corpus input. It is external data, not hand-authored model code. |
| `data/phones-<cache-id>.json` | Cache of phonemized words and tokenizer-related sound representations. The cache identifier changes when relevant source or tokenizer settings change. |
| `outputs/full/corpus.csv` | Cleaned corpus after filtering, gender-label normalization, phonemization and sound-form audits. |
| `outputs/full/ambiguous_spellings.csv` | Records spelling forms that were excluded because their source gender labels were ambiguous. |
| `outputs/full/ambiguous_sound_forms.csv` | Records sound forms associated with conflicting gender labels. |
| `outputs/full/rejected_pronunciations_or_lengths.csv` | Records rows rejected because pronunciation generation failed or the sequence exceeded the configured length. |
| `outputs/full/sound_key-{train,val,test}.csv` | Dataset partitions grouped so identical sound forms remain in one partition. |
| `outputs/full/head_group-{train,val,test}.csv` | Dataset partitions grouped with the heuristic compound-head grouping protocol. |
| `outputs/full/baselines.csv` | Metrics for majority, suffix and n-gram statistical baselines. |
| `outputs/full/neural_results.csv` | One result row for each completed neural training run, including split, seed, parameter count, metrics and runtime. |
| `outputs/full/summary.csv` | Aggregated neural results grouped by split, model and parameter count. |
| `outputs/full/attribution_audit.csv` | Outputs from positional and masking-based attribution checks. |
| `outputs/full/suffix_probes.csv` | Results from exploratory suffix and ending probes. |
| `outputs/full/*.png` | Plots generated by the notebook, such as learning curves, performance comparisons, attention maps and attribution figures. |
| `outputs/full/runs/<run-id>/config.json` | Exact configuration, vocabulary and package versions for one training run. |
| `outputs/full/runs/<run-id>/weights.pt` | PyTorch state dictionary for the selected checkpoint of one run. |
| `outputs/full/runs/<run-id>/history.csv` | Per-epoch training and validation history for one run. |
| `outputs/full/runs/<run-id>/result.json` | Final metrics, calibration values, parameter count and timing for one run. |
| `outputs/full/runs/<run-id>/test_predictions.csv` | Held-out test words, predictions and class probabilities for one run. |
| `outputs/full/export/model.pt` | Exported PyTorch state dictionary for the prespecified reference model. |
| `outputs/full/export/model.onnx` | Portable ONNX inference graph with dynamic batch and sequence dimensions. |
| `outputs/full/export/model.json` | JSON representation of the model weights, architecture, vocabulary and calibration metadata. |
| `outputs/full/export/manifest.json` | Standalone export metadata and provenance information. |
| `outputs/full/export/golden.json` | Reference token IDs and logits used to compare inference implementations. |
| `outputs/full/export/pronunciations.json` | Word-to-pronunciation dictionary. It contains pronunciation data and intentionally does not contain article labels. |
| `outputs/full/export/DATA_ATTRIBUTION.txt` | Attribution and licensing information for the external corpus and derived pronunciation data. |
| `outputs/full/export/deployment_metrics.json` | Exported file sizes and local ONNX Runtime inference measurements. |

Generated data, caches and training runs should generally be excluded from Git history. Publish selected results and deployment artifacts intentionally, after reviewing their licensing and size.

## Model export and deployment

The notebook exports the prespecified reference configuration from the `sound_key` split and the first training seed, rather than choosing a model based on test-set performance.

| Artifact | Purpose |
|----------|---------|
| `model.pt` | PyTorch state dictionary for further analysis or inference. |
| `model.onnx` | Portable inference graph with dynamic batch and sequence axes. |
| `model.json` | Model weights, architecture, tokenizer and calibration metadata. |
| `manifest.json` | Standalone metadata and provenance. |
| `golden.json` | Token IDs and reference logits for numerical parity tests. |
| `pronunciations.json` | Corpus word-to-sound dictionary; no article labels. |
| `deployment_metrics.json` | Serialized file sizes and local ONNX Runtime CPU latency. |

The export section checks ONNX Runtime outputs against PyTorch on held-out examples when executed successfully. The exported logits are in the order `der`, `die`, `das`; apply softmax to logits divided by the recorded temperature to reproduce the calibrated probabilities.

### Static browser inference site

```mermaid
flowchart LR
    A[Browser input] --> B[Compatible tokenizer or pronunciation lookup]
    B --> C[Token IDs]
    C --> D[Local model inference]
    D --> E[Article probabilities]
    D --> F[Layer states and attention]
    D --> G[One-sound masking effects]
    D --> H[Embedding space projection]
```

The interface in `site/` uses static HTML, CSS and JavaScript with ONNX Runtime Web. The model executes locally in the browser. The page shows sound tokens, token IDs, logits and temperature-scaled article probabilities. A guided layer view displays raw embeddings, positional vectors, both encoder outputs, both attention heads, Q/K/V projections, post-attention states, feed-forward activations, mean pooling, classifier channel contributions and final logits. The embedding map projects all 67 learned token vectors into three principal components and lists nearest neighbors using the original 16-dimensional vectors. The sound influence chart masks each phone in turn and shows the change in a selected article's logit. These extra calculations are inference only; the site contains no training path. ONNX Runtime Web is loaded from a pinned CDN version, so the first load needs network access.

The pronunciation dictionary enables inference for retained corpus words. Users may enter exact IPA tokens separated by `|` for other words. Arbitrary unseen written words still require a browser-compatible grapheme-to-phoneme implementation. Masking effects measure sensitivity to a token replacement, not a causal linguistic rule. The exported ONNX graph returns logits only, so the layer view reconstructs intermediate values from the exported JSON weights. Its reconstructed logits match all 30 golden cases with a maximum absolute difference below 0.000003. The page checks agreement with ONNX for each submitted word before showing the layer view. The embedding map uses three principal components and supports independent horizontal and vertical rotation by sliders or dragging. Three components provide another view of the learned vectors; they do not correspond to the three article classes. Its projected distances are not a phonetic metric.

The exported browser assets are now copied to `site/assets/`. To refresh them after a future training run:

```bash
cp outputs/full/export/model.onnx outputs/full/export/model.json \
   outputs/full/export/pronunciations.json \
   outputs/full/export/DATA_ATTRIBUTION.txt site/assets/
python3 -m http.server 8000 --directory site
```

Open `http://localhost:8000`. The site shows a waiting message when `model.onnx` or `model.json` is missing. If `pronunciations.json` is missing, direct token input remains available. The site's token IDs and copied ONNX logits were checked against all 30 cases in `outputs/full/export/golden.json`. Review the pronunciation dictionary's CC BY-SA attribution before publishing.

The workflow at `.github/workflows/pages.yml` publishes `site/` through GitHub Actions on pushes to `main` or `master` that change the site or workflow. It can also be run manually. It checks that the model and attribution assets exist before uploading the site. In the repository's **Settings → Pages → Build and deployment**, choose **GitHub Actions** as the source, then rerun the workflow. A `Get Pages site failed: Not Found` error at `configure-pages` means this one-time Pages setup is missing. Adding `enablement: true` with the workflow's default `GITHUB_TOKEN` will not create the Pages site because the action requires a separate token with repository administration or Pages write permission. The workflow does not train a model.

## Results and reproducibility

The full notebook has run. The reference model's two-seed results are:

| Split | Mean accuracy | Mean macro F1 |
|-------|--------------:|--------------:|
| `sound_key` | 0.8830 | 0.8678 |
| `head_group` | 0.7638 | 0.7070 |

These are descriptive results for this corpus and split protocol, not independent estimates across datasets. The experimental outputs also include:

- Accuracy, macro-F1 and per-class F1.
- Negative log-likelihood and expected calibration error, before and after temperature scaling.
- Mean and standard deviation across training seeds.
- Confusion matrices and training/validation learning curves.
- Parameter counts, raw FP32 storage and model-size comparisons.
- Local CPU inference latency, which is not a measurement of browser performance.

`baselines.csv`, `neural_results.csv` and `summary.csv` are the primary sources for reporting quantitative results. The plots and linguistic probes support the research discussion.

For reproducible experiments, retain the original corpus snapshot, dataset checksum, software and eSpeak versions, split files, model configuration and seeds. The notebook records relevant metadata, but exact numerical reproducibility across hardware and software environments is not guaranteed. Freeze the locally verified dependency versions before publishing results.

## Limitations

- **Ambiguity:** Some German nouns have different genders depending on their meaning. For example, `der Band`, `die Band` and `das Band` cannot all be distinguished from spelling alone, and some pronunciations also overlap. The corpus filters conflicting labels rather than claiming to resolve them.
- **Representation:** Pronunciation is generated from written text, not recorded audio. Improvements over character tokenization would indicate a useful representation or inductive bias, not additional independent acoustic evidence.
- **G2P errors:** eSpeak may mispronounce loanwords, compounds and homographs. Its output requires independent linguistic validation.
- **Dataset bias:** Filtering ambiguous, nonalphabetic and unsupported forms changes the population under study. Results apply to the retained lexicon.
- **Morphological leakage:** Heuristic compound grouping reduces certain overlaps but cannot guarantee complete morphological independence.
- **Parameter matching:** Embedding vocabularies and feature projections can produce different parameter counts even when encoder widths match. Report actual model sizes when comparing representations.
- **Interpretability:** Attention, masking and contextual contributions describe model behavior; they do not prove how humans assign grammatical gender.
- **Validation:** The 44-run grid and end-to-end export have completed locally. Browser interaction and GitHub Pages deployment have not yet been verified or published.

## References

1. Köpcke, K.-M., & Zubin, D. (1983). *Die kognitive Organisation der Genuszuweisung zu den einsilbigen Nomen der deutschen Gegenwartssprache.* [DOI](https://doi.org/10.1515/zfgl.1983.11.2.166)
2. Mortensen, D. R., et al. (2016). *PanPhon: A Resource for Mapping IPA Segments to Articulatory Feature Vectors.* [ACL Anthology](https://aclanthology.org/C16-1328/)
3. Vaswani, A., et al. (2017). *Attention Is All You Need.* [arXiv](https://arxiv.org/abs/1706.03762)
4. Jain, S., & Wallace, B. C. (2019). *Attention is not Explanation.* [ACL Anthology](https://aclanthology.org/N19-1357/)
5. Bernard, M., & Titeux, H. (2021). *Phonemizer: Text to Phones Transcription for Multiple Languages in Python.* [DOI](https://doi.org/10.21105/joss.03958)
6. Fedden, S., Guzmán Naranjo, M., & Corbett, G. G. *Typology meets statistical modeling: The German gender system.* [Journal article](https://www.cambridge.org/core/journals/language/article/typology-meets-statistical-modeling-the-german-gender-system/8731EB0CEE0FC59EA9A33BEA6311EEDD)
7. [German Nouns dataset](https://github.com/gambolputty/german-nouns), derived from [German Wiktionary](https://de.wiktionary.org/).

These references motivate the linguistic representation, architecture and analysis. They do not establish the novelty or effectiveness of this particular model.

## Licensing and attribution

The upstream German Nouns dataset is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Attribute the upstream project and Wiktionary contributors, identify the source snapshot and describe any transformations when redistributing derived corpus files or pronunciation dictionaries. Review the upstream attribution requirements and preserve the applicable license terms.

The license for original PhonoGender source code has not yet been selected. Third-party dependencies and linguistic resources retain their respective licenses. Review model-weight and derived-data licensing before publication; do not assume that a code license automatically covers the dataset or all generated artifacts.
