# Automated Grain Size Analysis in Metals Using Procedural Micrograph Generation

Code of the paper of the same title.

A U-Net regresses grain boundaries from a grayscale micrograph. It is trained **only on procedurally generated images**
(no annotated micrograph is used to update its weights). The boundary map is thresholded and skeletonised, and an
ASTM E112 module measures the grain size number G with random test lines, the pooled intercept, the end rule and a
confidence interval.

```
src/gbr_unet/
  synth.py      the two generators: make_voronoi, make_metallographic
  model.py      GBR U-Net
  infer.py      tiled inference, input scale, optional grey-level matching
  measure.py    test lines, pooled intercept, E112 number G and interval, metal mask, boundary F1
  calibrate.py  |dG| and F1 grids over (t, m) and the calibration rule
  gsat.py       comparison segmentation: NIST GSAT, optical-etched settings
  data.py       loader of the public Grain 316L benchmark
scripts/
  train.py            train a network on one generator
  reproduce_316L.py   end-to-end reproduction of the 316L results of the paper
  reproduce_gsat_316L.py        the same for the GSAT segmentation (CPU only)
  measure_image.py    measure one image
  download_grain.py   download the public 316L benchmark
  generate_samples.py write example images of the generators
  export_weights.py   strip a checkpoint to inference weights
  run_all.sh          the whole pipeline in one go
tests/              E112 module (analytic lattice, exact Voronoi geometry, end rule, interval), generators, tiling
```

## Install

```
pip install -e .            # Python >= 3.10, PyTorch; run `python scripts/generate_samples.py samples` to look at the generators
pip install pytest && pytest tests
```

## Reproduce the 316L numbers

0. Everything at once: `scripts/run_all.sh` (download, training of the six networks, calibration, test evaluation).
1. Download the public Grain 316L benchmark (DOI 10.5281/zenodo.22039777, CC BY 4.0): `python scripts/download_grain.py data`. The folder must contain `Grain/val` and `Grain/test` with `images/` and `masks/`.
2. Put the six trained networks in `weights/` as `voronoi_s{1,2,4}.pt` and `metallographic_s{1,2,4}.pt`:
   download them from the release page (`gh release download v1.0 -R AMCO-UniPD/metal_grain -D weights`)
   or train them (next section).
3. Run

```
python scripts/reproduce_316L.py --data /path/to/download --weights weights --work work316 --workers 8
```

For each generator and training seed the script runs the network on the 40 validation images at several input scales
(with and without grey-level matching), chooses scale, matching, component cutoff `m` and, in the calibrated comparison,
logit threshold `t` on the validation images only. It reports the error on G (`|dG|`, mean over the 165 test images and
over seeds) and the boundary F1 (3 px tolerance), with 95 % bootstrap intervals over images and paired differences between
the two networks. Logits are cached in `--work`. Use a fresh work directory after changing weights or input data.

Values of the paper on Grain 316L (`|dG|` / boundary F1):

| Network      | Fixed threshold (t = 0) | Calibrated threshold |
|--------------|-------------------------|----------------------|
| GBR-Voronoi  | 0.96 / 0.49             | 0.38 / 0.50          |
| GBR-Metal    | 0.51 / 0.58             | 0.35 / 0.59          |
| GSAT seg. + E112 | 0.60 / 0.49         | 0.41 / 0.56          |

The GSAT row is reproduced by `python scripts/reproduce_gsat_316L.py --data /path/to/download --workers 8`.

Every run of boundary pixels crossed by a test line counts once, with half a count for each line end on a boundary.
The same rule is applied to predicted and annotated boundaries. Retraining gives slightly different numbers.

## Train

```
python scripts/train.py --gen voronoi        --seed 1 --out weights/voronoi_s1.pt
python scripts/train.py --gen metallographic --seed 1 --out weights/metallographic_s1.pt
```

4000 steps, batch 16, 256x256 tiles, about 70 minutes on one GPU. The reference weights were trained with an earlier
version of this script (same generators, loss and optimiser, different random streams); retraining can change the scores.

## Measure a micrograph

```
python scripts/measure_image.py image.png --weights weights/metallographic_s1.pt --um-per-px 0.5 --scale 0.35 --t 3.5 --m 30
```

`scale`, `t` and `m` depend on the material and magnification and must be calibrated on a few annotated images of the
same kind (`calibrate.py`). Pass `--metal-mask` for images that contain resin or substrate.

## Not included

The industrial micrographs and annotations used in the paper (AISI 304/409 and Incoloy 800) are not public. The other comparison methods of the paper (SAM, MatSAM, Cellpose-SAM, the supervised U-Net, and the public weights of Ozaki et al.) are not part of this repository.

## Acknowledgement

`gsat.py` re-implements the optical-etched segmentation example of the [Grain Size Analysis Tools](https://github.com/usnistgov/grain-size-analysis-tools) of the National Institute of Standards and Technology (NIST). Its masks are measured here with the E112 intercept count, not with GSAT's own measurement.

## License

MIT License (see `LICENSE`). The Grain 316L benchmark has its own licence (CC BY 4.0).
