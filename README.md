# FlashSfM-Accel

## SfM acceleration v1

This fork of [FlashSfM](https://github.com/harryzhangzhx/FlashSfM/tree/eefa597536ebf11c272cc613cd42bde6b11905ae)
changes pair selection and bundle adjustment (BA). The [upstream project](#upstream-project) section contains the
original paper and its results.

### RTX 5090 results

On four Zip-NeRF scenes (6,109 photos), the two changes cut SfM time from **22.03 s to 12.93 s** (1.70× speedup).
London accounted for the largest time saving. We registered 104 more photos there on average and cut the time
from 7.55 s to 3.87 s.

| Configuration | SfM (s) | Time saved | Registered | AUC@1° | AUC@5° | Shared AUC@5° |
|---|---:|---:|---:|---:|---:|---:|
| Upstream (`eefa597`) | 22.034 | 0% | 5,931.0 | 83.23 | 92.57 | 97.31 |
| e-means + bidirectional voting | 19.086 | 13.38% | 6,051.2 | 85.03 | 95.43 | 97.18 |
| Optimized BA | 16.730 | 24.07% | 5,940.6 | 83.86 | 92.93 | **97.53** |
| Both (default) | **12.932** | **41.31%** | **6,053.6** | **85.15** | **95.64** | 97.28 |

The [pose metric](flashsfm/evalpose.py) counts a pair as a failure if either photo is unregistered. Across all
photos, AUC@5° rose from 92.57% to 95.64%. On the 5,808 photos that registered in every run of their scene,
it changed little, from 97.31% to 97.28%.

<details>
<summary>Results by scene and timing protocol</summary>

Each cell gives the median SfM time in seconds and the mean AUC@5° in percent.

| Scene | Photos | Upstream | e-means + bidirectional voting | Optimized BA | Both |
|---|---:|---:|---:|---:|---:|
| NYC | 990 | 2.706 / 97.58 | 1.919 / 97.51 | 2.383 / 97.33 | 1.965 / 97.75 |
| London | 1,874 | 7.547 / 82.61 | 6.476 / 92.44 | 5.189 / 84.46 | 3.870 / 93.03 |
| Alameda | 1,734 | 6.293 / 96.13 | 5.717 / 97.60 | 4.646 / 96.21 | 3.423 / 97.50 |
| Berlin | 1,511 | 5.489 / 93.98 | 4.976 / 94.17 | 4.513 / 93.74 | 3.675 / 94.27 |

We used the `fastest` preset on one RTX 5090. All four configurations used full-resolution images, including
Berlin at 4000 × 2280 (`Images(..., limit=4001)`). We warmed up each configuration on the full scene, then
rotated the run order over five rounds per scene. An interruption in Alameda required a second warm-up.
We kept all 80 timed runs.

The [timer](benchmarks/sfm/ours.py) starts after image decoding and stops when the GPU finishes SfM.
Each run extracts SIFT features from scratch. Runs with e-means also include vocabulary training and block
selection. We excluded file output and pose evaluation.

We sum the four scene medians for time and the four scene means for registered photos. For relative pose
AUC (%), we average the five runs per scene and give each scene equal weight. The second row uses e-means
and bidirectional voting with the upstream BA solver. Set `emeans_bidir=False` on this branch for the third row.

</details>

<details>
<summary>RTX 3060 results with the same optimized BA solver</summary>

On the same four scenes, enabling e-means and bidirectional voting reduced SfM time from **96.62 s to 74.80 s**
(22.58%). We ran each configuration three times per scene and summed the mean times. This test used a
224-photo warm-up and smaller SIFT batches for Berlin.

Mean AUC@5° rose from 89.01% to 95.53%. One London run with the original voting method scored 46.15%,
well below the other two runs (81.79% and 83.35%). Taking the median AUC@5° per scene before averaging
gave 91.84% and 95.49%, respectively.

</details>

### Build and run SfM

For SfM alone, clone this branch and use a Python environment with CUDA-enabled PyTorch and a compatible CUDA compiler.
The following commands assume an RTX 3060, PyTorch 2.7.1+cu126 and CUDA 12.6.

```sh
git clone --branch sfm-accel-v1 https://github.com/wolegequwangge/FlashSfM-Accel.git
cd FlashSfM-Accel
python -m pip install numpy pillow simplejpeg==1.10.1 faiss-cpu==1.16.1
NVCC=nvcc CUDA_ARCH=sm_86 bash build.sh
PYTHONPATH=. python verify/ba.py
PYTHONPATH=. python verify/vote.py
```

For an RTX 5090, we used PyTorch 2.8.0+cu128, CUDA 13.0 and `CUDA_ARCH=sm_120`. Use a fresh build directory when
switching GPU architectures. For an existing install, add the Faiss dependency and rebuild the CUDA library.
Install `opencv-python-headless` for non-JPEG photos.

Use the [camera-only example](#use) below. By default, `pipeline.run` uses e-means to select candidate blocks of
eight images, retaining nearby blocks and the union of each block's top 16 distant neighbors. For each candidate
image pair it uses the smaller of the two directional vote counts for ranking. Small scenes can bypass pruning.
Pass `emeans_bidir=False` to restore the original voting path. Both settings use the optimized BA solver, which
reuses the linearization after rejected steps and solves only for free parameters. The separate
`photo_collections.run` entry point retains its own voting path.

## Upstream project

**From photos to camera poses in a fraction of a second, and to a trained 3D Gaussian Splatting model in about one second.**

Hao Xuan Zhang<sup>1,2</sup> · Zhengbo Zou<sup>2</sup>

<sup>1</sup> The University of British Columbia  <sup>2</sup> Columbia University

[Paper](https://arxiv.org/abs/2612.45186) · [Install](#install) · [Use](#use) · [Reproduce](#reproduce-the-paper) · [Citation](#citation) · [Acknowledgements](#acknowledgements) · [DOI: 10.5281/zenodo.25646203](https://doi.org/10.5281/zenodo.25646203)

![Cameras found for the garden scene, and quality against time](docs/teaser.png)

FlashSfM is a complete structure-from-motion pipeline in CUDA with a thin PyTorch layer: SIFT, pair selection, matching, relative poses
(5-point algorithm with RANSAC), rotation averaging, position estimation and bundle adjustment. It has no learned components and needs no COLMAP.
[InstantGS](https://github.com/jonggul2/InstantGS) is included as a submodule and trains the Gaussians in the same process, without
intermediate files.

![Reconstructions with their cameras in red](docs/cameras.jpg)

## Results
One desktop (RTX 4090, Ryzen 7 5800X), the same two settings for every scene. Times are means per scene in a running process, after a
warm-up run.

**Warm-up:** before timing, the program runs once on the same scene without being timed. After that the GPU context exists, the kernels are
loaded, memory buffers of the right size are allocated and the photo files are in the memory of the operating system. The first run on a new
scene is slower: 0.1 to 0.3 s in a running process and about 0.5 s right after the start of the program (setting Fastest, photos to Gaussians,
three scenes), plus a few seconds to start Python.

**Photos to Gaussians**, 13 scenes of Mip-NeRF 360, Tanks and Temples and Deep Blending. Every 8th photo is held out.

<!-- VIEWS -->
|  | cameras | training | total | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| **Ours, `fastest`** | 0.36 s | 0.59 s | **0.95 s** | 26.87 | 0.827 | 0.233 |
| **Ours, `fine`** | 0.59 s | 1.22 s | **1.81 s** | 27.41 | 0.844 | 0.210 |
| Reference poses + InstantGS | not counted | 0.84 s |  | 27.18 | 0.841 | 0.215 |
| GLOMAP + InstantGS | 348 s | 0.84 s | 349 s | 26.86 | 0.833 | 0.224 |
| FastMap + InstantGS | 254 s | 0.67 s | 255 s | 24.21 | 0.768 | 0.307 |
| InstantSfM + InstantGS | 324 s | 0.84 s | 325 s | 26.10 | 0.816 | 0.240 |
| VGGT-μ, refined + InstantGS | 58.7 s | 0.84 s | 59.5 s | 26.00 | 0.831 | 0.232 |
| VGGT-μ + InstantGS | 3.55 s | 0.60 s | 4.15 s | 19.86 | 0.538 | 0.499 |
<!-- /VIEWS -->

![Held-out views rendered after training on the cameras of each method](docs/views.jpg)

For each scene the picture shows the held-out view with the median PSNR over the methods, so none was picked by hand.

`fine` trains for longer and from more points than InstantGS with the reference poses. With identical training, our poses give 27.04 dB and
the reference poses 27.18 dB.

**Photos to camera poses**, pose accuracy as AUC at 1° / 5° in % (higher is better), intrinsics unknown. Times start at the photo files. For
Tanks and Temples we use the feature databases published with FastMap, so only the solver time is known there; ours includes features and
matching.

<!-- POSES -->
|  | Mip-NeRF 360 (9) | time | Tanks and Temples (21) | solver time | ETH3D (25) | time |
|---|---|---|---|---|---|---|
| **Ours, `fastest`** | 88.8 / 97.7 | 0.42 s | 83.4 / 94.6 | 0.65 s | 80.3 / 92.7 | 0.26 s |
| **Ours, `fine`** | 90.9 / 98.1 | 0.63 s | 85.7 / 95.1 | 1.10 s | 80.7 / 93.0 | 0.28 s |
| GLOMAP | 94.4 / 98.9 | 331 s | 81.8 / 86.8 | 405 s | 69.5 / 81.3 | 30.4 s |
| FastMap | 88.8 / 97.7 | 226 s | 52.7 / 78.7 | 41.0 s | 39.1 / 65.4 | 32.8 s |
| InstantSfM | 83.7 / 92.4 | 292 s | 72.7 / 82.2 | 328 s | 34.6 / 54.8 | 36.6 s |
| VGGT-μ, refined | 82.0 / 94.6 | 55.1 s | 11.2 / 56.2 | 83.8 s (total) | 81.2 / 94.8 | 9.50 s |
| VGGT-μ | 3.8 / 55.4 | 3.80 s | 12.3 / 63.9 | 1.01 s | 8.7 / 48.0 | 2.25 s |
<!-- /POSES -->

FlashSfM is not the most accurate method everywhere: GLOMAP is more precise at 1° on 15 of the 21 Tanks and Temples scenes and on all of
Mip-NeRF 360, and refined VGGT-μ is slightly better on ETH3D. VGGT-μ has no lens distortion model, which costs it accuracy on Tanks and Temples, where
the photos are not undistorted. InstantSfM and refined VGGT-μ ran out of GPU memory on Courthouse, which counts as 0. The
[paper](https://arxiv.org/abs/2612.45186) has the full comparison.

**Known weak points.** Buildings with parts that look alike can be put together wrongly (Courthouse, Palace), and results on such scenes vary
between runs. Few photos with little overlap can lose cameras (ETH3D lounge: 6 of 10 placed). Above about 1500 photos, `fine` is clearly more
reliable than `fastest`.

## Install
You need Linux, an NVIDIA GPU (RTX 30-series or newer, tested on an RTX 4090 with 24 GB), driver 575 or newer, `git`, `curl`, `g++`,
[uv](https://docs.astral.sh/uv/) and about 20 GB of disk space.

**1. Get the code**, including InstantGS:

    git clone --recursive --branch sfm-accel-v1 https://github.com/wolegequwangge/FlashSfM-Accel.git
    cd FlashSfM-Accel

**2. Install.** Everything goes into this folder; nothing on the system is changed, and no system CUDA is needed:

    setup/install.sh

For another GPU than an RTX 40-series card, set its architecture, e.g. `CUDA_ARCH=sm_86 setup/install.sh` for the RTX 30-series. Only the
RTX 4090 has been tested.

**3. Check it** with your own photos (undistorted, taken with one camera) or a video:

    toolchain/igs/bin/python try_it.py

| installed into | |
|---|---|
| `third_party/InstantGS` | the Gaussian trainer, unmodified, at the version we tested |
| `toolchain/igs` | Python environment with InstantGS compiled in; runs everything from photos to Gaussians |
| `toolchain/cuda` | CUDA compiler for our library |
| `.venv` | Python environment for videos and benchmarks |

## Use
Your own photos or video, with a stopwatch; the results are saved as a `.ply` model and a COLMAP-format camera model:

    toolchain/igs/bin/python try_it.py                # --fine for better quality

One folder of photos:

    toolchain/igs/bin/python raw2gs.py path/to/photos --setting fastest --runs 3 --out results/my_scene

Only the cameras, from Python:

```python
from flashsfm import pipeline
from flashsfm.export import write_colmap
from flashsfm.io import Images

photos = Images("path/to/photos")
r = pipeline.run(photos)                                    # undistorted photos, focal length unknown
r = pipeline.run(photos, opt_k=True, aspect=False)          # photos straight from a camera: also estimates radial distortion
r = pipeline.run(photos, KM=4096, KW=8192)                  # the 'fine' setting
r.R, r.c, r.fxy, r.X, r.reg                                 # rotations, centers, focal lengths, points, which photos were placed
write_colmap(r, "sparse/0")
```

Internet photo collections, where every photo has its own camera, use `flashsfm.photo_collections.run`. All settings are in `CFG` in `flashsfm/pipeline.py`.

`python tools/render_cameras.py path/to/photos out.png` (with `toolchain/igs/bin/python`) draws a reconstruction with its cameras, as in the picture above.

`.ply` files are in InstantGS's compressed format; use its viewer.

## Reproduce the paper
Download the data (about 3 GB for view synthesis, about 150 GB for all SfM datasets):

    .venv/bin/python tools/download_data.py data
    benchmarks/sfm/download.sh                        # needs 7z; or only: download.sh eth3d

Our own results need nothing else:

    toolchain/igs/bin/python benchmarks/end_to_end.py fastest fine                       # view synthesis, 13 scenes, about 5 minutes
    .venv/bin/python benchmarks/sfm/ours.py fastest,fine m360 eth3d_known eth3d tnt      # camera poses

Install the methods we compare with (each in its own environment, about 40 GB together):

    benchmarks/baselines/install_instantsfm.sh        # also installs COLMAP 4.2, which contains GLOMAP
    benchmarks/baselines/install_fastmap.sh
    benchmarks/baselines/install_vggtmu.sh
    benchmarks/baselines/install_3dgs.sh              # optional, the original 3DGS

Then `benchmarks/reproduce.sh` runs the experiments and rebuilds the tables of this page. It takes about a day, nearly all of it for the
compared methods, and continues where it stopped if it is interrupted.

## Layout
| | |
|---|---|
| `csrc/`, `flashsfm/` | the SfM library: CUDA kernels and the Python pipeline |
| `raw2gs.py`, `try_it.py` | photos to Gaussians; interactive version |
| `tools/` | dataset download, video to frames, lens correction, pictures and videos of the results |
| `benchmarks/` | all experiments; `sfm/` camera poses, `nvs_baselines/` view synthesis, `baselines/` installation of the compared methods |
| `verify/` | checks that do not rely on our own evaluation code: anonymized photo copies, outside wall clock, COLMAP's matches, a second renderer |
| `docs/` | the paper and the pictures of this page |

## Citation
```bibtex
@misc{zhang2026flashsfm,
  title  = {Subsecond Structure from Motion: From Photos to Trained Gaussians in About One Second},
  author = {Zhang, Hao Xuan and Zou, Zhengbo},
  year   = {2026},
  eprint = {2612.45186},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url    = {https://arxiv.org/abs/2612.45186}
}
```
If you train Gaussians with it, please also cite [InstantGS](https://github.com/jonggul2/InstantGS).

## Acknowledgements
This project is inspired by [InstantGS](https://github.com/jonggul2/InstantGS) and [InstantSfM](https://github.com/cre185/InstantSfM).
We also thank the authors of [COLMAP](https://github.com/colmap/colmap), [GLOMAP](https://github.com/colmap/glomap),
[FastMap](https://github.com/pals-ttic/fastmap), [VGGT-μ](https://github.com/davnords/VGGT-Mu) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), and of the datasets we use.

## License
FlashSfM is released under the [Apache License 2.0](LICENSE). InstantGS (also Apache 2.0) and the compared methods keep their own licenses. InstantSfM (CC BY-NC 4.0) and the original 3D Gaussian Splatting code
are restricted to non-commercial use; they are only downloaded if you install them for the comparison.
