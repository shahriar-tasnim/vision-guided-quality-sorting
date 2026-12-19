# Learned inspection: GOOD-only anomaly detection

This replaces, or adds a second opinion to, the six hand-tuned rule checks in
`perception/foundationpose_ros_multi.py`. The model learns what GOOD parts look like from
images of GOOD parts only. Labelled defects are used only to measure performance.

```
RGB-D frame + SAM mask + FoundationPose pose + CAD mesh
        │
        ▼  canonical.py: pose-normalised, metric top view of the part
           ├─ pose refinement: z/tilt from the measured top surface, x/y/yaw by matching
           │  the projected CAD silhouette to the SAM mask (≈0.1 mm / 0.1° in the twin)
           ├─ rgb   colour, background removed
           ├─ geom  depth residual vs CAD, missing/extra material, height
           └─ CAD-residual defect mask
        │
        ▼  detector.py: three signals, each z-scored against out-of-fold GOOD parts
           ├─ rgb   patch kNN (DINOv2 / AnomalyDINO, or WideResNet / PatchCore)
           ├─ geom  patch kNN on the geometry image
           └─ blob  area of the largest CAD disagreement (no weights, interpretable)
        │
        ▼  part score = max over signals of the median over frames  →  DEFECT if > threshold
```

The canonical view is the key step. Wherever a part lies in the ROI, however it is rotated
and however the wrist camera is tilted, the same point on the part lands on the same pixel.
The model then only has to learn GOOD appearance and sensor noise, not every pose. This
uses what the cell already has: the CAD mesh and the FoundationPose pose.

## Does it have to be trained on the real hardware?

| Step | Real robot + camera needed? | Notes |
|---|---|---|
| Collect GOOD images | **Yes** | The memory bank must hold *your* camera's noise, *your* lighting and *your* parts' surface finish. Twin images are not a substitute. |
| Collect labelled test parts | **Yes** | A few dozen GOOD and DEFECT parts, including subtle defects, for an honest evaluation. |
| Training | No | Any PC with an NVIDIA GPU (the FoundationPose PC is fine). It stores features and runs cross-validation, with no gradient training. Expect minutes. CPU works, but slowly. |
| Running it | Yes (in the loop) | The model runs inside the perception node on the same GPU, scoring every 5th tracked frame. |
| Pipeline testing, defect-size study | No | `twin_synth.py` renders GOOD and defective parts in the MuJoCo twin (see below). |

## Workflow on the real cell

Install on the perception PC, inside the FoundationPose conda env, pinning the torch it already
has so pip cannot swap it for a new CUDA build (that would break FoundationPose's compiled
extensions):

```bash
conda activate foundationpose_ros
pip freeze | grep -E '^(torch|torchvision)==' > /tmp/torch-pins.txt   # your current versions
pip install "timm>=0.9.16" -c /tmp/torch-pins.txt
```

On Ubuntu, never use the system `pip`: it refuses with "externally-managed-environment". The first run downloads the DINOv2 weights from the
Hugging Face hub. After that, `HF_HUB_OFFLINE=1` works offline. Run the
`python -m learned_inspection.…` commands from the repository root. The node, copied into
FoundationPoseROS2, finds the package through `--learned_path`, `$LEARNED_INSPECTION_PATH`,
`~/xarm_ros2_ws` or `~/Documents/xarm_ros2_ws`.

**1. Collect GOOD parts** (one session per part type, or mixed). Present each GOOD part many
times at different spots and angles in the ROI, under the usual lighting. Aim for **≥ 30
presentations per part type**, spread over several physical GOOD parts if you have them.

```bash
python3 foundationpose_ros_multi.py --log_dataset ~/li_data/train --log_label GOOD
```

**2. Collect a labelled test set.** Use different presentations, and ideally different
physical parts and a different day. After each decision, press `g` (GOOD) or `d` (DEFECT).
`s` skips; skipped parts are saved as unlabeled.

```bash
python3 foundationpose_ros_multi.py --log_dataset ~/li_data/test
```

Each logged frame also stores the raw RGB-D crop, pose and K (`raw/`), so the canonical
views can be re-computed later. Each part's metadata records the rule checks' verdict, so
the evaluation can compare rules and the learned model **on the same parts**.

**3. Train** (GOOD only). Defaults: DINOv2 ViT-S/14 for both images, 448 px, 5 folds.

```bash
python -m learned_inspection.train --data ~/li_data/train --out ~/li_models
```

**4. Evaluate.**

```bash
python -m learned_inspection.evaluate --models ~/li_models --data ~/li_data/test \
       --out ~/li_report --save-maps
```

This prints AUROC, average precision, recall at zero false rejects, the confusion matrix at
the saved threshold, the AUROC of each signal, and *rules / either / both* side by side.
`maps/` holds anomaly-map overlays of every part, named TP/FP/FN/TN, which show where the
model looked.

The default threshold is the highest out-of-fold GOOD score + 1 (z units). To set it from
labelled defects instead, split the labelled data into *validation* and *test* folders and
run `evaluate --fit-threshold` on validation only. Then report the test numbers.

**5. Run it in the loop.**

```bash
python3 foundationpose_ros_multi.py --learned_model ~/li_models --decision either \
        --log_dataset ~/li_data/live     # optional: keep logging for retraining
```

| `--decision` | DEFECT when |
|---|---|
| `rules` | rule checks say DEFECT (learned score is only logged) |
| `learned` | learned score > threshold |
| `either` (default) | rules **or** learned. Safest while you build trust in the model. |
| `both` | rules **and** learned. Fewest false rejects. |

The JSON on `/anomaly_detection/result` gains `learned` (score, threshold, per-signal z) and
`rule_decision`. The bridge still only reads `is_anomaly`, so nothing downstream changes.

### Node flags

| Flag | Default | Meaning |
|---|---|---|
| `--log_dataset DIR` | off | write canonical views + raw crops of every inspected part |
| `--log_label {ask,GOOD,DEFECT}` | `ask` | `ask`: g/d prompt after each decision; else a fixed label for the session |
| `--log_every N` | 5 | use every N-th of the 25 tracked frames (logging and scoring) |
| `--learned_model DIR` | off | models from `train` |
| `--decision` | `either` | see table above |
| `--learned_device` | `cuda` | |
| `--learned_path DIR` | auto | folder containing `learned_inspection/` if not in the repo root or `~/xarm_ros2_ws` |

## Testing without the robot: the digital twin

`twin_synth.py` cuts real geometric defects into the parts with mesh booleans: corner chips,
edge notches, top dents, through-holes (and rim chips on the cylinder), in subtle (3–5 mm),
medium (5–9 mm) and large (9–14 mm) sizes. It renders them with the calibrated wrist camera
at the inspection pose. Each frame gets D435-style depth noise, a jittered "SAM" mask and a
pose from the twin's ICP estimator, so the pose errors are realistic (2–5 mm, up to 8°). The
frames go through the same `NodeHooks` the perception node calls.

```bash
python -m learned_inspection.twin_synth --out ~/li_twin/train --parts rectangle --n-good 40
python -m learned_inspection.twin_synth --out ~/li_twin/test  --parts rectangle --n-good 30 --n-defect 36 --seed 1
python -m learned_inspection.train    --data ~/li_twin/train --out ~/li_twin_models
python -m learned_inspection.evaluate --models ~/li_twin_models --data ~/li_twin/test --save-maps --out ~/li_twin_report
```

**Results in the twin.** These use the weight-free `raw` backbone for both images, because
pretrained weights could not be downloaded where this was built. DINOv2 should do better on
the colour signal. Conditions: depth noise about 2 mm at the part, ±20° yaw anywhere in the
ROI, and ICP poses off by 2–5 mm and up to 8° before refinement (0.1 mm / 0.1° after).
Scores are per presented part (median of 3 frames), with DEFECT as positive:

| Part | Train GOOD | Test GOOD / DEFECT | AUROC | Recall, 0 false rejects | Default threshold: recall / precision |
|---|---|---|---|---|---|
| rectangle | 40 | 30 / 36 | 0.944 | 80.6 % | 52.8 % / 100 % |
| cube | 20 | 14 / 19 | 1.000 | 100 % | 94.7 % / 100 % |
| cylinder | 20 | 16 / 17 | 0.960 | 82.4 % | 70.6 % / 100 % |

By defect size, all parts together: **large (9–14 mm) 100 %**, **medium (5–9 mm) 100 %** at
zero false rejects (79 % at the default threshold), **subtle (3–5 mm chips, 1.5–2.5 mm-deep
dents) 58 %** (25 %). No GOOD test part was rejected. The default threshold (highest
out-of-fold GOOD + 1) is deliberately cautious. For the rectangle it was set by one GOOD part
at the most extreme placement (ROI corner, 18° yaw), the clearest sign that the GOOD
training parts must cover every position and angle the cell sees. Set the threshold on a
labelled validation set for real use.

<p align="center"><img src="../docs/images/learned_anomaly_maps.jpg" width="95%"
alt="Anomaly maps on twin parts: colour signal left, geometry signal right"/><br/>
<sub>Anomaly maps (colour signal left, geometry signal right) on twin test parts. The missed
subtle dent (bottom left) shows a faint hot spot below the threshold.</sub></p>

Rule checks are not part of the twin. The comparison that matters, rules vs learned on the
*same real parts*, comes from `evaluate` on data logged by the node.

`anomalib_benchmark.py` runs Anomalib models (Patchcore, AnomalyDINO, Padim, …) on the
same canonical images and reports the same part-level metrics, for a paper comparison.

Tests and the twin generator run in their own env, on any machine (no ROS needed):

```bash
conda create -n learned_inspection python=3.10 -y && conda activate learned_inspection
# torch AND torchvision from the CPU index first: timm needs torchvision, and fetching it from
# PyPI drags in the latest CUDA torch (~1 GB of wheels) to match
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r learned_inspection/requirements.txt
MUJOCO_GL=egl python -m pytest -q learned_inspection/tests            # MUJOCO_GL=osmesa without a GPU
```

## Second opinion from a vision-language model (cloud API)

`vlm.py` sends a part's canonical views to a vision-language model (Claude, `claude-opus-5-5`
by default) and gets back a structured verdict: GOOD/DEFECT, a defect probability, the defect
type (chip, notch, dent, hole, crack, scratch, ...), a coarse location on the view, a
confidence and a one-line description. It needs no training: one or two GOOD reference views
of the same part and face are sent with each request, and because the canonical view is
pose-normalised they line up pixel-for-pixel with the part under inspection. It runs alongside
the patch-kNN detector, not instead of it, and nothing in the perception node changes.

Setup, inside the perception env (no GPU needed for this part):

```bash
conda activate foundationpose_ros
pip install "anthropic>=2.23" "pydantic>=2"
ant auth login            # browser sign-in to a Claude Console account, or: export ANTHROPIC_API_KEY=sk-ant-...
```

If Claude Code ever warns that its own `/login` is expiring, run `/login` there first, so it
does not switch to the Console sign-in above.

Compare it with the learned detector on the same labelled parts:

```bash
python -m learned_inspection.evaluate --models ~/li_models --data ~/li_data/test --out ~/li_report
python -m learned_inspection.vlm_evaluate --data ~/li_data/test --refs ~/li_data/train \
       --patchcore ~/li_report/scores.csv --out ~/li_vlm_report --dry-run    # count requests first
python -m learned_inspection.vlm_evaluate --data ~/li_data/test --refs ~/li_data/train \
       --patchcore ~/li_report/scores.csv --out ~/li_vlm_report
```

It prints the same part-level numbers as `evaluate` (AUROC and AP on the defect probability,
recall at zero false rejects, the confusion matrix of the VLM's own verdict), the rule checks
and the learned detector on the same parts, their OR/AND with the VLM, and how often the
learned detector and the VLM agree. On twin data it also reports how often the VLM named the
right defect type. `vlm_scores.csv` holds each part's verdict and description.

| Flag | Default | Meaning |
|---|---|---|
| `--refs DIR` | none | dataset whose GOOD parts are used as references (the train set) |
| `--n-refs N` | 2 | GOOD reference presentations per key; 0 = zero-shot |
| `--frames N` | 1 | frames per presentation sent (each is one request; the part score is the median) |
| `--no-geom` | off | send the colour view only, not the depth-vs-CAD geometry image |
| `--effort` | `medium` | `low` ... `max`: more thinking costs more tokens and time |
| `--model` | `claude-opus-5-5` | any Claude model id |
| `--limit N` | all | at most N parts per key and label, for a cheap first look |
| `--workers N` | 4 | parallel requests |
| `--dry-run` | off | print how many requests would be sent, call nothing |

Every answer is appended to `vlm_answers.jsonl` in `--out` as it arrives, so an interrupted
run resumes without paying twice, and failed requests are retried on the next run. Use a new
`--out` for each model or flag setting. The reference images sit in the prompt cache, so after
the first part of each key they are billed at about a tenth of the input price. A request
holds about six images of ~500 tokens each plus the instructions. At the default settings,
expect a few US cents per part (an estimate: the run prints the tokens it used). The server-side
refusal fallback is on (`--no-fallback` turns it off), so a rare policy decline is re-run on
another model inside the same request.

One image, e.g. to try it on a single logged frame:

```bash
python -m learned_inspection.vlm --rgb ~/li_data/test/rectangle_h30/rgb/defect/<frame>.png \
       --geom ~/li_data/test/rectangle_h30/geom/defect/<frame>.png \
       --ref ~/li_data/train/rectangle_h30/rgb/good/<frame>.png --part rectangle_h30 --res-mm 0.5
```

Offline tests (no key, no network): `python -m pytest -q learned_inspection/tests/test_vlm.py`.

Limits: the model sees the same top view as the detector, so side-wall defects and dents below
the depth noise are equally out of reach. Its defect probability is a stated estimate, coarser
than a kNN distance, so AUROC can suffer from ties. A cloud call takes seconds, too slow for
every tracked frame: in the loop it would suit a per-part second opinion or an explanation for
the operator, not the 25-frame tracking path. Local (offline) VLMs are not covered yet.

## Notes and limits

* **Top face only.** The canonical view covers the face seen from above. Side-wall defects
  need a second, tilted view: the calibration waypoints could be reused for that.
* **Depth noise sets the floor for dents.** At the inspection distance (~0.45–0.5 m) a D435
  has 1–2 mm of depth noise, so dents shallower than ~2 mm are found by colour or not at all.
  A short-range camera (D405) or a lower inspection pose would help most.
* **One model per resting face.** Keys are `<part>_h<height mm>`, e.g. `cylinder_h89`
  (upright) and `cylinder_h60` (lying). A face with no model falls back to the rules.
* **Symmetry.** Training adds 180°-rotated GOOD views (FoundationPose may flip a symmetric
  part's yaw), and 90° steps for square faces.
* **Pose refinement** assumes the FoundationPose error is < 15 mm and < 20°. Larger errors
  are left uncorrected, and the frame will look anomalous.
* **Relabel** a mis-keyed part: `python -m learned_inspection.logger relabel ~/li_data/test <sid> good`.
* The `rgb/` and `geom/` folders use Anomalib's Folder layout (`good/`, `defect/`):
  `python -m learned_inspection.anomalib_benchmark --train ~/li_data/train --test ~/li_data/test --keys rectangle_h30`.
