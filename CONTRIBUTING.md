# Development and feedback

The license is undecided. Please start with an issue for proposed changes. Keep personal Drive links, credentials, checkpoints, private data and executed notebook outputs out of issues and commits.

## Verify a change

1. Use Python 3.11 or 3.12 and install requirements-inference.txt for native inference.
2. Run `python -m unittest discover -s tests` from the root. The synthetic tests need no imagery, network or weights.
3. When editing inference, keep the shared functions in thermal_rgb.py and the fourth cell of IR_to_RGB.ipynb in sync. Run the tests again.
4. For model changes compare the same checkpoint and scenes in single-pass and four-pass modes. Report RGB and chroma MAE, runtime, patch count and split method. Examine edges, water and low-contrast regions at native scale. Keep test scenes separate from training and model selection.

## Report a problem

Include your OS, Python and PyTorch versions, CPU or GPU, command, input dimensions and sanitized traceback. For GeoTIFF alignment issues include CRS, pixel size and whether the two bands share a grid. Only share samples you may redistribute.
