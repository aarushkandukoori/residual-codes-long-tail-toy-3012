# Residual codes versus flat buckets on a long-tailed target

On a synthetic long-tailed target, the demo compares a coarse-to-fine residual code (8 codes per level, up to 4 levels) with one flat bucket set of equal leaf count, reporting test reconstruction error and training samples per class.

Inspired by Cui et al., RQ-Reg: A Residual-Quantization-Based Framework for Continuous Value Prediction in Recommender Systems (arXiv:2602.23012). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/residual-codes-long-tail-toy-3012/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Codes per residual level | 8 |
| Training samples (count) | 20000 |
| Residual code, depth 1: held-out MAE (log1p units) | 0.156597 |
| Residual code, depth 2: held-out MAE (log1p units) | 0.034564 |
| Residual code, depth 3: held-out MAE (log1p units) | 0.007628 |
| Residual code, depth 4: held-out MAE (log1p units) | 0.00273 |
| Flat buckets, depth 1: held-out MAE (log1p units) | 0.156597 |
| Flat buckets, depth 2: held-out MAE (log1p units) | 0.022344 |
| Flat buckets, depth 3: held-out MAE (log1p units) | 0.003804 |
| Flat buckets, depth 4: held-out MAE (log1p units) | 0.000669 |
| Residual code, depth 4: median samples per class | 1431.0 |
| Flat buckets, depth 4: median samples per cell | 5.0 |

- At depth 1 both encodings share one codebook, and both give a held-out mean absolute error of 0.156597 in log1p space, as the built-in check expects.
- As depth grows, both errors fall, and the flat buckets reconstruct the target more closely. At depth 4 the flat error is 0.00067 and the residual error is 0.00273.
- The flat buckets spread the training data thin. At depth 4 the 4096 flat cells have a median of 5.0 training samples, and 99.9% of them have fewer than 10.
- The residual code keeps many more samples per class. At depth 4 its classes have a median of 1431 training samples, although the smallest has only 2.
- The mean gap between neighboring codes drops from 0.7964 at level 1 to 0.0749 at level 3, then rises to 0.2435 at level 4. So in this run the cost of an off-by-one code does not shrink steadily with depth.

## Limits

- This is a toy illustration on synthetic data the script generates. It does not use the paper's data, and it is not a test of the paper's method.
- No predictor is trained. The run measures only how well each encoding stores the target and how many samples each class gets, not how hard the classes are to predict.
- The results come from a single run on one synthetic draw, so the exact numbers could change with other random draws or other settings.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
