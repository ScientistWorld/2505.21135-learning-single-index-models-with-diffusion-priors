# Train/Test Evaluation Design Notes (hardening iteration)

## Layout

- `eval/train/` and `eval/test/` each hold their own `evaluate.py`, `harness.py`, `metrics.py`, `problems.py`, `split_secret.json` and LPIPS lin weights. They share no code: the harness and metrics files are byte-identical copies.
- `problems.py` differs only in:
  - `SLICE`;
  - `NUM_INSTANCES` (train 256, test 512);
  - `PROTECT_WHILE_SOLVING` (test only);
  - the secret, which sets the image parity (train even CIFAR-10 test indices, test odd), the selection and view seeds, and the matrix and noise seeds.
- Neither evaluator imports `method/` or reads `scoring/reference.json`.

## Scoring contract

- The methods are `solvers/*.py` (`reconstruct(A, y, prior, task)`) plus the evaluator-owned `backprojection`.
- Metrics are `psnr`, `ssim`, `lpips` and `nfe` per experiment, written under `experiments.<exp>.results.<method>`.
- Worst values (PSNR 0, SSIM −1, LPIPS 1, NFE 150) are used for any failure. The scores file is deleted first and always rewritten.
- NFE is counted by the evaluator, by class-level forward wrapping and by input-layer convolution dispatch. The budget is enforced per batch of 64.
- `eval/test/` is unreadable while solver code runs, and changes to it disqualify the method.

## Why these choices

The red-team report on the earlier artifact-reading evaluator showed:

- trust in method-written targets, data range, NFE and seeds;
- CIFAR never scored;
- digits too easy, so a mean image and nearest-neighbour search tied the reference;
- missing, NaN and forged results surviving;
- SIM-DMS outranking the reference through the NFE term.

`HARDENING.md` lists each fix with before and after scores.
