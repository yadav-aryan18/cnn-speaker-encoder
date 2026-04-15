# CNN Speaker Verification with GE2E Loss

This repository implements a complete speaker verification pipeline built around a compact convolutional speaker encoder and the Generalized End-to-End (GE2E) loss. The system converts speech into fixed-dimensional speaker embeddings, compares those embeddings with cosine similarity, and supports preprocessing, training, evaluation, and inference from a single codebase.

## Project Summary

The project is designed for text-independent speaker verification and for downstream voice-cloning style workflows where a stable speaker embedding is needed from arbitrary speech. In this repository:

- raw `.wav` files are converted into log-mel spectrogram chunks,
- each chunk is encoded by a 4-layer CNN,
- chunk embeddings are L2-normalized and compared with cosine similarity,
- GE2E loss is used to make same-speaker embeddings compact and different-speaker embeddings separable,
- evaluation is reported in Equal Error Rate (EER), and
- inference utilities export embeddings as text vectors.

## Why This Design

This repository makes a deliberate trade-off: instead of using a recurrent d-vector encoder, it uses a 2-D CNN over mel-spectrogram chunks.

That choice fits the rest of the implementation well:

- the preprocessing pipeline already converts utterances into fixed-width overlapping chunks,
- the model benefits from full GPU parallelism over time-frequency patches,
- Global Average Pooling removes the need for a heavier temporal pooling mechanism,
- L2-normalized embeddings pair naturally with cosine scoring and GE2E, and
- the resulting encoder is simple enough to train, inspect, and integrate into a larger voice-cloning stack.

## Model Performance Evaluation

The model was trained on LibriTTS `train-clean-100` and was evaluated on LibriTTS `test-clean` set. The evaluated performance is as follows:

| Evaluation split | Encoder | Loss | EER | Threshold |
| --- | --- | --- | ---: | ---: |
| LibriTTS `test-clean` | 4-layer CNN speaker encoder | GE2E | 6.72% | 0.446 |

**Important Note:** The repository's `gpu_eer.py` evaluation path samples speakers and utterances randomly before scoring pairs, so repeated runs can vary slightly unless the sampling process is fixed.

## System Architecture

```id="arch1"
Audio Waveform
      ↓
Log-Mel Spectrogram
      ↓
Chunking (overlapping segments)
      ↓
CNN Encoder (4 layers)
      ↓
Global Average Pooling
      ↓
Fully Connected Layer (256-dim)
      ↓
L2 Normalization
      ↓
Speaker Embedding
      ↓
Cosine Similarity → Verification Decision
```

### Encoder details

The core model is defined in [cnn_fc_model.py](cnn_fc_model.py).

| Stage | Operation | Purpose |
| --- | --- | --- |
| Input | `(B, 1, F, T)` mel chunk | Single-channel time-frequency patch |
| Conv block 1 | `Conv2d(1 -> 32, k=(5, 5), pad=2)` + BN + ReLU + MaxPool `(2, 1)` | Learn local speaker cues while reducing frequency resolution |
| Conv block 2 | `Conv2d(32 -> 64, k=(5, 5), pad=2)` + BN + ReLU + MaxPool `(2, 1)` | Increase channel capacity and continue frequency compression |
| Conv block 3 | `Conv2d(64 -> 128, k=(5, 5), pad=2)` + BN + ReLU | Build higher-level spectro-temporal speaker patterns |
| Conv block 4 | `Conv2d(128 -> 128, k=(5, 5), pad=2)` | Final convolutional refinement |
| Pooling | Adaptive average pooling to `(1, 1)` | Collapse spatial dimensions into a single descriptor |
| Projection | `Linear(128 -> 256)` | Map pooled features into speaker embedding space |
| Output normalization | `F.normalize(..., p=2, dim=1)` | Project embeddings to the unit hypersphere |

### Why the CNN keeps the time axis meaningful

The pooling layers use kernels `(2, 1)`, so they compress the frequency axis while preserving the time axis. That means the network still sees temporal ordering across the chunk, but does so with convolutional receptive fields rather than recurrent state.

## Why CNN Instead of a Regular LSTM Here

LSTM-based d-vectors are a classic baseline for speaker verification and remain useful, especially when sequence modeling is the primary concern. However, for this repository's chunked mel-spectrogram setup, the CNN is a better engineering fit because **for fixed-width overlapping mel chunks, a CNN is the simpler, faster, and more deployment-friendly choice.**

For reference, an open-source GE2E d-vector implementation such as [yistLin/dvector](https://github.com/yistLin/dvector) uses a 3-layer LSTM with attentive pooling as its default speaker encoder, which is a useful comparison point for the more traditional recurrent design.

## Data Pipeline

The default training and evaluation protocol is configured in [configs/config.yaml](configs/config.yaml).

### Dataset splits used by this repository

The datasets used for training were organised according to the following structure under the `Datasets/` folder:

- training data: `LibriTTS/train-clean-100`
- validation data: `dev-clean`-style preprocessed chunks in `Datasets/validation_set`
- test data: preprocessed chunks in `Datasets/test_dataset`
- inference input: `Datasets/inference_set/input`

### Expected raw dataset layout

```text
Datasets/
  LibriTTS/
    train-clean-100/
      speaker_id/
        chapter_id/
          utterance.wav
```

### Preprocessing steps

The preprocessing logic lives in [preprocess_librosa.py](preprocess_librosa.py) and is reused by the inference path.

1. Load waveform with `librosa.load(..., sr=24000, mono=True)`.
2. Trim low-energy leading and trailing silence with `librosa.effects.trim(..., top_db=30)`.
3. Compute a power mel-spectrogram.
4. Convert power to dB.
5. Split the spectrogram into overlapping fixed-length chunks.
6. Standardize each chunk with z-score normalization.
7. Save training chunks to compressed `.npz` files.

### Default feature settings

| Parameter | Value | Where it comes from |
| --- | ---: | --- |
| Sample rate | 24000 Hz | hard-coded in preprocessing / inference |
| FFT frame length | 1024 samples | `dataset.frame_length` |
| Spectrogram hop length | 256 samples | `0.25 * frame_length` |
| Mel bins | 80 | `dataset.n_mels` |
| Frames per chunk | 150 | `dataset.frames_per_chunk` |
| Chunk overlap | 25% | `slide_window = 0.25 * frames_per_chunk` |
| Chunk stride | 75% of chunk width | `chunk_hop = frames_per_chunk - slide_window` |

## Training Workflow

Training is implemented in [model_training.py](model_training.py).

### Training loop summary

1. Load preprocessed chunks through `SpectrogramDataset`.
2. Build GE2E-style batches with `BatchSampler`, using:
   - `N = num_spks = 32`
   - `M = num_utts = 8`
3. Pass a batch of shape `(N * M, 1, F, T)` through the CNN encoder.
4. Reshape embeddings to `(N, M, D)` for GE2E.
5. Compute GE2E loss.
6. Backpropagate with AMP and gradient clipping.
7. Save checkpoints and metric histories.
8. Periodically compute validation separation, EER, and t-SNE plots.

### Default optimization settings

| Parameter | Value |
| --- | ---: |
| Epochs | 300 |
| Learning rate | `1e-4` |
| Gradient clipping | 3.0 |
| Optimizer | `AdamW` |
| Scheduler | `ReduceLROnPlateau` |
| Embedding size | 256 |
| Mixed precision | enabled on CUDA via `GradScaler` |
| Multi-GPU | `DataParallel` when more than one GPU is visible |

## Mathematical Formulation

This repository uses standard speaker-embedding math with a GE2E objective.

### 1. Mel-spectrogram extraction

Given waveform `y`, the code computes a power mel-spectrogram:

`M = Mel(|STFT(y)|^2)`

and then converts it to dB:

`X = power_to_db(M)`

For the main speaker-encoder inference path, the code uses `ref=np.max`, which makes the dB values relative to each utterance's peak energy.

### 2. Chunk normalization

For each chunk `X_chunk`, the repository applies per-chunk z-score normalization:

`X_norm = (X_chunk - mean(X_chunk)) / (std(X_chunk) + 1e-6)`

This removes per-chunk mean shifts and stabilizes the scale seen by the encoder.

### 3. Embedding projection and L2 normalization

Let the CNN encoder produce a vector `z` in `R^256`. The final embedding is:

`e = z / ||z||_2`

where

`||z||_2 = sqrt(sum_j z_j^2)`

This is exactly what `torch.nn.functional.normalize(..., p=2, dim=1)` does in the model code.

### 4. GE2E centroids

For speaker `j` and utterance index `i`, let `e_{ji}` be the embedding. The speaker centroid is:

`c_j = (1 / M) * sum_i e_{ji}`

For the same-speaker comparison term, GE2E uses a leave-one-out centroid:

`c_j^(-i) = (1 / (M - 1)) * sum_(m != i) e_{jm}`

This matches the logic in [ge2e.py](ge2e.py), where the current utterance is excluded from its own speaker centroid before scoring.

### 5. Similarity matrix

The GE2E similarity score between `e_{ji}` and centroid `c_k` is:

`S_{ji,k} = w * cos(e_{ji}, c'_k) + b`

where `c'_k` is the leave-one-out centroid when `k = j` and the normal centroid otherwise, and:

`cos(a, b) = (a^T b) / (||a||_2 ||b||_2)`

The learnable scale `w` and bias `b` are implemented in [ge2e.py](ge2e.py).

### 6. Softmax GE2E loss

This repository trains with the softmax GE2E variant:

`L(e_{ji}) = -log( exp(S_{ji,j}) / sum_k exp(S_{ji,k}) )`

The code also contains a contrastive variant, but `model_training.py` currently selects:

```python
criterion = GE2ELoss(init_w=1.0, init_b=0.0, loss_method="softmax")
```

### 7. EER

Equal Error Rate is the operating point where:

`FAR(t) = FRR(t)`

The evaluation code in [gpu_eer.py](gpu_eer.py) computes pairwise cosine similarities on GPU, performs a coarse threshold sweep in `[-1, 1]`, then refines the threshold around the best coarse point.

## Repository Layout

```text
encoder/
  configs/
    config.yaml
  Datasets/
    LibriTTS/
    Pre_Processed_NPZ_Chunks/
    validation_set/
    test_dataset/
    inference_set/
  saved_checkpoints/
  Plots/
  cnn_fc_model.py
  config_loader.py
  custom_dataset.py
  ge2e.py
  gpu_eer.py
  graph_curves.py
  model_inference.py
  model_test.py
  model_training.py
  preprocess_librosa.py
```

### File-by-file purpose

| File | Role |
| --- | --- |
| `cnn_fc_model.py` | CNN speaker encoder definition |
| `config_loader.py` | YAML config loading plus CLI overrides |
| `custom_dataset.py` | Dataset, GE2E batch sampler, and collate function |
| `ge2e.py` | GE2E loss implementation |
| `gpu_eer.py` | GPU-based EER estimation |
| `graph_curves.py` | Validation plots and t-SNE visualization |
| `model_training.py` | Main training loop |
| `model_test.py` | Checkpoint evaluation on test data |
| `preprocess_librosa.py` | Training preprocessing and generic inference preprocessing |
| `model_inference.py` | Export embeddings to a text file |


## Installation

Install the Python dependencies listed in [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

Current dependencies:

- `torch`
- `numpy`
- `librosa`
- `matplotlib`
- `scikit-learn`
- `tqdm`
- `pyyaml`
- `pandas`

## Configuration

The repository is controlled from [configs/config.yaml](configs/config.yaml). The loader also exposes scalar config values as CLI overrides.

Examples:

```bash
python model_training.py --num_epochs 100 --learning_rate 5e-5
python model_test.py --saved_checkpoint_path ./saved_checkpoints/encoder_checkpoint_latest.pt
```

Important path keys:

- `paths.train_path`
- `paths.val_path`
- `paths.test_path`
- `paths.infer_in_path`
- `paths.infer_out_path`
- `paths.saved_checkpoint_path`

## How to Use the Project

### 1. Preprocess the training data

```bash
python preprocess_librosa.py
```

This creates compressed chunk files under `Datasets/Pre_Processed_NPZ_Chunks` and writes a metadata CSV.

### 2. Train the speaker encoder

```bash
python model_training.py
```

What happens during training:

- the script resumes from an existing checkpoint if one is present,
- loss and learning-rate histories are saved as `.npy`,
- validation separation and EER are computed every 5 epochs,
- t-SNE and loss/LR plots are generated every 10 epochs.

## t-SNE Snapshot Gallery

The repository already saves t-SNE visualizations under `Plots/ScatterPlots`. The three snapshots below show the embedding geometry at epochs 120, 150, and 190.

### Epoch 120

![t-SNE epoch 120](images/t-SNE_epoch_120.png)

### Epoch 150

![t-SNE epoch 150](images/t-SNE_epoch_150.png)

As the training progresses, the model learns to differentiate between different speakers.
### Epoch 190

![t-SNE epoch 190](images/t-SNE_epoch_190.png)

### Interpreting the clusters

**Note on Cluster Fragmentation:** Some speakers exhibit sub-clustering, meaning the same color can appear as two or more separated groups. This is a known artifact of t-SNE preserving local manifolds, and it likely reflects variance in utterance length or phonetic content within the same speaker profile. The important signal is that there is very little inter-speaker overlap or color mixing, which indicates strong discriminative separation.

In speaker identification, a single speaker does not have just one "sound." A single identity can occupy several local modes in the embedding space. The separate groups of the same color often represent:

- **Vocal States:** One group may correspond to normal speech while another captures louder, softer, breathier, whispered, or more expressive speech.
- **Linguistic Variance:** Short, abrupt utterances can cluster apart from longer, more prosodic sentences even when they come from the same speaker.

For that reason, t-SNE should be read as a local neighborhood visualization rather than a literal class-separation proof. In this project, the main takeaway from these plots is that same-speaker points remain locally coherent while different speakers still occupy largely distinct regions.

### 3. Evaluate a checkpoint

```bash
python model_test.py
```

This loads the configured checkpoint and reports EER on the configured test set.

### 4. Run standard inference and export embeddings

```bash
python model_inference.py
```

This path reads `.wav` files from `paths.infer_in_path`, computes chunk embeddings, averages them into one utterance embedding, L2-normalizes the result, and writes a text file to `paths.infer_out_path`.

## Benchmark Context and Comparison Tables

### Important benchmarking caveat

Directly comparable public EER numbers for the exact protocol used by this repository (`LibriTTS train-clean-100` style training with the repository's current `test-clean` evaluation claim) are scarce. For that reason, the tables below separate:

- the repository's own reported result,
- same-corpus-family references, and
- architecturally related but not directly comparable baselines.

### A. Repository and close-corpus benchmark context

| System | Backbone / method | Dataset / protocol | Reported metric | How comparable? | Source |
| --- | --- | --- | --- | --- | --- |
| This repository | 4-layer CNN + GAP + FC + GE2E | LibriTTS `test-clean` (repository-reported) | EER 6.72%, threshold 0.446 | Exact project result | Own Finding by inferencing on `LibriTTS/test-clean` |
| Cho et al. (2020) | Speaker embedding jointly trained with TTS | LibriTTS | Reports absolute EER improvement of 2.06 points over i-vectors and 0.28 points over a speaker-classification baseline | Same corpus family, but the abstract does not expose the absolute final EER in the page used here | [ISCA 2020](https://www.isca-archive.org/interspeech_2020/cho20b_interspeech.html) |
| MathWorks i-vector (CSS) | i-vector + cosine similarity scoring | LibriSpeech test set | EER about 6.73% | Adjacent corpus family, not same corpus or split | [MathWorks](https://www.mathworks.com/help/audio/ug/i-vector-score-normalization.html) |
| MathWorks i-vector (PLDA) | i-vector + PLDA scoring | LibriSpeech test set | EER about 1.11% | Adjacent corpus family and stronger backend; not an apples-to-apples comparison | [MathWorks](https://www.mathworks.com/help/audio/ug/i-vector-score-normalization.html) |

### B. Architecturally related reference point

| System | Encoder family | Training / eval data | Reported EER | Relevance |
| --- | --- | --- | --- | --- |
| `yistLin/dvector` | 3-layer LSTM + attentive pooling + GE2E | VoxCeleb1 official test splits | 12.0% on `veri_test.txt`, 11.9% on `veri_test2.txt` | Useful open-source recurrent GE2E baseline, but not comparable by dataset | [GitHub README](https://github.com/yistLin/dvector) |

### How to interpret these tables

- The **6.72%** number is based on the inferencing on `LibriTTS/test-clean`subset.
- The **Cho et al.** result is important because it is one of the few LibriTTS-based speaker-embedding references surfaced in public search, but the source page used here reports delta improvements rather than the final absolute EER.
- The **MathWorks i-vector** numbers give useful context for classical baselines on the closely related LibriSpeech family, but they are not the same corpus and not the same protocol.
- The **LSTM d-vector** reference should be treated as architectural context, not as direct benchmark competitor for this repository.

## Which loss function is used?

GE2E loss is used for this project because it optimizes the geometry that the final verification system actually uses:

- same-speaker embeddings are pulled together,
- confusing cross-speaker cases are emphasized during optimization.

The original GE2E paper reports that the loss reduces training time and improves EER relative to the earlier tuple-based objective, which is one reason it remains a strong choice for compact embedding models.

## Limitations

These limitations are visible from the current repository design:

- evaluation in the code is sampling-based and therefore slightly stochastic,
- the current reported result is on clean speech rather than noisy or far-field speech,
- no augmentation pipeline is included yet,
- the model is intentionally lightweight and is not a modern ECAPA/ResNet-scale encoder,
- back-end scoring is cosine similarity only; there is no PLDA or score normalization module in this repository.

## Future Improvements

Probable next steps for the project include:

- training on larger datasets such as larger LibriTTS subsets or VoxCeleb,
- adding augmentation (noise, reverberation, room simulation),
- replacing the CNN with a stronger modern speaker encoder such as ECAPA-TDNN or ResNet,
- adding deterministic evaluation protocols and fixed-pair test lists,
- introducing a stronger verification backend such as PLDA or score normalization,
- exporting TorchScript or ONNX checkpoints for deployment.

## Acknowledgements

- GE2E loss implementation was adapted from the open-source GE2E repository: <https://github.com/cvqluu/GE2E-Loss/tree/master>.
- The project uses the LibriTTS corpus as its primary speech source.
- The training and evaluation stack is built with PyTorch, Librosa, NumPy, Matplotlib, and scikit-learn.

## References

1. Li Wan, Quan Wang, Alan Papir, Ignacio Lopez Moreno. "Generalized End-to-End Loss for Speaker Verification." Google Research, 2017.  
   https://research.google/pubs/generalized-end-to-end-loss-for-speaker-verification/
2. Heiga Zen et al. "LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech."  
   https://www.openslr.org/60/
3. Jaejin Cho et al. "Learning Speaker Embedding from Text-to-Speech." Interspeech 2020.  
   https://www.isca-archive.org/interspeech_2020/cho20b_interspeech.html
4. MathWorks Audio Toolbox example: "i-vector Score Normalization."  
   https://www.mathworks.com/help/audio/ug/i-vector-score-normalization.html
5. yistLin. "dvector: Speaker embedding trained with GE2E loss."  
   https://github.com/yistLin/dvector
6. Maros Jakubec et al. "Deep speaker embeddings for Speaker Verification: Review and experimental comparison." Engineering Applications of Artificial Intelligence, 2024.  
   https://www.sciencedirect.com/science/article/abs/pii/S0952197623014161

## License

This repository is distributed under the [MIT License](LICENSE).
