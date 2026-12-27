# RNNoise in Python

A from-scratch Python implementation of **RNNoise** (J.-M. Valin, *"A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement"*, 2018): real-time, full-band (48 kHz) speech denoising that combines a classical DSP pipeline with a small recurrent neural network.

Built as the course project for EEE/ECE F434 Digital Signal Processing at BITS Pilani.

## How it works

Classical signal processing does the heavy lifting; the network only decides how much of each frequency band to keep.

1. **Framing:** 20 ms frames (960 samples) with a 10 ms hop, Vorbis window. The window satisfies the Princen–Bradley condition, so overlap-add reconstructs the signal perfectly (round-trip error at machine precision).
2. **FFT:** 481 bins per frame, 50 Hz apart.
3. **Bands:** bins grouped into 22 triangular, Bark-like bands (layout from the Opus codec).
4. **Features:** 34 per frame: 22 BFCCs (DCT of log band energies) plus first and second differences of the first 6.
5. **Network:** Dense 24 → GRU 24 (voice activity) → GRU 48 (noise) → GRU 96 → 22 sigmoid band gains. 84,359 parameters.
6. **Post-processing:** gains are smoothed (`g = max(0.6·g_prev, g_new)`, eq. 9 of the paper), floored at 0.1, interpolated back to 481 bins and applied to the spectrum.
7. **Synthesis:** inverse FFT, window, overlap-add; speech is levelled to −20 dBFS using the network's voice-activity output.

Training targets are the ideal band gains `sqrt(E_clean / E_noisy)`. The loss is `(sqrt(g) − sqrt(g_hat))² + 0.5 · BCE(vad)`.

## Results

21 unseen test files from the VoiceBank-DEMAND (Valentini) test set, speakers p232 and p257:

| Method | SNR (dB) | STOI |
| --- | --- | --- |
| Noisy input | 6.6 | 0.873 |
| Spectral subtraction (baseline) | 8.5 | 0.870 |
| Official RNNoise (v0.1) | 12.0 | 0.885 |
| **This implementation** | **12.6** | **0.890** |
| Ideal gains (oracle upper bound) | 13.7 | 0.959 |

Performance is comparable to the official implementation on this test set. The official RNNoise removes more noise during pauses (−14.1 dB vs −11.9 dB), mainly because it uses pitch features, a pitch filter and far more varied training data.

Training: 100 epochs on the 28-speaker training set (3,060 training / 339 validation sequences of 10 s). Validation loss fell from 0.283 to 0.178 without overfitting; see `train_log.txt`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/stft.py` | Framing, Vorbis window, FFT, overlap-add |
| `src/bands.py` | 22 triangular bands, band energies, gain interpolation |
| `src/features.py` | 34 input features and training targets |
| `src/dataset.py` | Builds the training set from clean/noisy file pairs |
| `src/model.py` | The GRU network |
| `src/train.py` | Training loop |
| `src/denoise.py` | Full pipeline: noisy WAV in, clean WAV out |
| `src/baseline.py` | Spectral subtraction baseline and SNR/STOI scoring |
| `run_rnnoise.py` | Runs the official RNNoise binary for comparison |
| `demo/` | Local web page to record or upload audio and compare outputs |
| `rnnoise_model.pt` | Trained weights |

## Usage

Requires Python 3.10+.

```bash
pip install -r requirements.txt      # on Windows, setup.bat does this in a virtual environment
```

Denoise a file:

```bash
python src/denoise.py rnnoise_model.pt input.wav output.wav
```

Run the demo page (then open http://127.0.0.1:8765):

```bash
python demo/server.py
```

Train from scratch with the [VoiceBank-DEMAND dataset](https://datashare.ed.ac.uk/handle/10283/2791), extracted into `data/`:

```bash
python src/dataset.py data/clean_trainset_28spk_wav data/noisy_trainset_28spk_wav data/train.npz
python src/train.py data/train.npz my_model.pt 100
```

To compare against the official RNNoise, build `examples/rnnoise_demo` from [xiph/rnnoise](https://github.com/xiph/rnnoise) (tag v0.1), place the binary next to `run_rnnoise.py`, and run `python run_rnnoise.py input.wav output.wav`.

## Differences from the paper

- The 8 pitch-related features and the pitch comb filter (eqs. 5–6) are not implemented, so the network has 34 inputs instead of 42.
- No data augmentation (eq. 7); training uses the VoiceBank-DEMAND set as is.
- The voice-activity labels come from a simple energy threshold on the clean speech.
- Added a 0.1 gain floor (reduces choppiness) and speech loudness normalisation.

## Authors

Rik Sengupta and Rohan Priyan Vassoudevane. Thanks to AdityaChandra06 for running the training on his GPU and building the demo page. AI assistance (Claude) was used as a tutor and coding aid.

## References

- J.-M. Valin, "A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement," IEEE MMSP, 2018. [arXiv:1709.08243](https://arxiv.org/abs/1709.08243)
- C. Valentini-Botinhao, "Noisy speech database for training speech enhancement algorithms and TTS models," University of Edinburgh, 2017.
- Official implementation: [xiph/rnnoise](https://github.com/xiph/rnnoise)
