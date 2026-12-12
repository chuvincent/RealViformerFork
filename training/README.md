# Five-frame RealViformer fine-tuning

Run the commands from the root of RealViformerFork. Install PyTorch with the
appropriate device support, NumPy, OpenCV and einops. The ffmpeg and ffprobe
executables must be on PATH. The local Mac run used PyTorch 2.13 on MPS and
FFmpeg with libx264, MPEG-4 and MJPEG. No network or cloud account is required.

## Paired data

Make a JSON manifest with train and validation lists, for example

```json
{
  "train": ["data/scene1.mkv", "data/scene2.npy"],
  "validation": ["data/scene3.mkv"]
}
```

Use different source scenes for each split. Reserve additional scenes outside
both lists to evaluate native exports. File hashes detect identical files,
including renamed copies. They cannot detect a re-encode of the same scene.
Paths resolve relative to the manifest. Use upright SDR videos or RGB uint8
arrays of shape [frames, height, width, 3]. Each needs at least five frames
and both dimensions at least four times the crop size. Videos decode to RAM up
to --limit frames per clip. The defaults take five consecutive frames from
the first 60 and train on 64×64 inputs with 256×256 targets.

## Train, resume and evaluate

```sh
python -m training.train --manifest /path/manifest.json --weights /path/weights.pth \
    --run /path/experiment --steps 420 --interval 60 --device mps
python -m training.train --manifest /path/manifest.json --weights /path/weights.pth \
    --run /path/experiment --steps 480 --interval 60 --device mps --resume
python -m training.train --manifest /path/manifest.json --weights /path/experiment/best.pth \
    --run /path/independent-reload --device mps --evaluate
python -m unittest discover -s tests -p 'test_*.py'
```

Use a fresh directory for training or evaluation. Resume takes the **total**
number of steps and checks the original weight digest, source digests and
training settings. The sampler seeds each step independently. Device and
codec changes can introduce numerical differences. With no explicit device
the trainer tries CUDA, MPS and then CPU.

The local December 12 run has its manifest, source data, configuration and
checkpoints in `../../weights/reviveframe-adaptive-20261212/`. To repeat it,
use `../../conda-envs/realviformer-mlx/bin/python`, the manifest there and
`../../weights/weights.pth` with a fresh run directory and the first command's
settings. Copy the entire run before experimenting with resume to preserve
the selected checkpoint.

## What is optimized

By default only upconv1, upconv2, conv_hr and conv_last train (315,587 parameters). The
restoration backbone and flow remain frozen. One degradation profile applies
to a whole window, with independent noise per frame. The seven profiles cover
area downsampling, camera JPEG, H.264, motion blur, older MPEG-4 with colour
bleed, low-light noise and double encoding. Flips and time reversal are paired.

The training objective combines RGB reconstruction with a differentiable
approximation of the app's luminance blend and sharpening. A robust penalty
on luma error, spatial error differences and temporal error differences
discourages spurious detail and flicker. The proxy uses OpenCV Lanczos and a
Gaussian approximation. It does not reproduce native sampling, the selective
ringing limit, colour management or video encoding exactly.

Validation always uses the same clean, camera, web and legacy samples at
15% strength. Selection minimizes the mean robust luma penalty plus 0.30 times
the spatial penalty and 0.25 times the temporal penalty. The starting model
competes at step zero. The RGB MAE diagnostic is independent of this selection
criterion. `metrics.jsonl` logs every evaluation. `best.pth` contains the
selected model and `latest.pt` holds the resumable optimizer and last model.
A lower validation loss is insufficient evidence of better exported video.

## Edge-aware continuation

The second run starts from the selected 420-step weights with a new Adam
optimizer. The manifest's optional `train_groups` is parallel to `train`.
Each string identifies a collection. The sampler rotates through groups and
randomly picks one clip per turn. This gives the original four clips half of
the updates and the 64 excerpts from one film the other half. Without groups
the original deterministic order is preserved. Preparation of one subsequent
window can overlap GPU processing.

```sh
python -m training.train --device mps --steps 3200 --interval 160 \
    --weights ../../weights/reviveframe-adaptive-20261212/best.pth \
    --manifest ../../weights/reviveframe-adaptive-edge-20261212/manifest.json \
    --lr 0.000015 --edge-weight 0.35 --patience 5 --minutes 28 \
    --run /path/to/new-run
```

The local time budget ends the run at a completed update with a final
validation, so step counts vary. To reproduce the same sequence specify the
last logged step and omit the timer. To continue, copy the saved run, set
`--run` to that copy and pass `--resume` with a higher total step count. Keep
the same initial weights, ordered files, groups, seed, crop, interval,
learning rate and loss settings. To score a selected checkpoint in a fresh
directory use `--weights path/to/best.pth --evaluate --edge-weight 0.35`
with the same manifest. The last checkpoint can differ from the best one.

With edge loss enabled, selection adds the weighted luminance outside the
target's 5×5 range near strong edges. A 7×7 dilation surrounds reference
pixels whose local range is at least 40/219. Normalization uses a 5% area
floor. This is a training approximation. Native validation measures encoded
luma values and includes the app's own filtering and overlapping windows.
`base_objective` excludes the extra term for comparisons with earlier runs.
`--refine` additionally unfreezes the refinement block at 10% of the main
learning rate. The two December checkpoints used the four default layers.

Training excerpts from *Tears of Steel* (CC) Blender Foundation |
[mango.blender.org](https://mango.blender.org/about/),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
The local data folder records the excerpt times and extraction steps.

## Core ML

From the sibling mac-video-upscaler checkout run

```sh
bash scripts/export-adaptive-models.sh /absolute/path/to/best.pth /new/path/to/export
```

The export keeps the original model separate and builds both aspect ratios
and OS variants. Verify the selected weights with matched native exports and
held-out clips before changing a default. The mac-video-upscaler evaluation
report documents the December benchmark and its limitations.
