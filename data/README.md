# Test audio

No audio ships with this repository. The scripts expect 16 kHz mono WAVs here:

- `data/gate4/n0_16k.wav` to `n7_16k.wav`: normal bearing clips from the DCASE Task 2 machine sound data (section 00, source domain).
- `data/gate4/a0_16k.wav` to `a3_16k.wav`: anomalous clips from the same section.
- `data/gate4/x0_whine_16k.wav`: a normal clip with a 3.2 kHz tone added, the positive control.
- `*_48k.wav`: the same clips resampled to 48 kHz (`scipy.signal.resample_poly`), for the 48 kHz path.

`tools/cache_mels.py` reads the published DCASE parquet shards for the 3,100-clip evaluation in `tools/eval_dcase.py`.
Any normal and anomalous clips of one machine work for the live demo: enrol on the normals, then play the rest.
