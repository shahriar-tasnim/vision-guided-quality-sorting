#!/usr/bin/env python3
"""Run the xArm5 quality-sorting digital twin.

Examples
--------
  # one sorting cycle, print the report
  python run_twin.py

  # record a video (mp4 or gif) of the cycle with the wrist camera picture-in-picture
  python run_twin.py --record docs/twin_demo.mp4

  # interactive MuJoCo viewer (needs a display); keeps sorting new layouts until you close it
  python run_twin.py --viewer --set rectangle.z_grasp=20

  # Monte-Carlo: 50 random layouts with 3 mm pose noise
  python run_twin.py --trials 50 --scenario random --pose-noise-mm 3

  # what-if: try a different grasp height for the rectangle
  python run_twin.py --set rectangle.z_grasp=20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

if not os.environ.get("DISPLAY") and "--viewer" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless offscreen rendering

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from xarm5_twin import cell_config as C  # noqa: E402
from xarm5_twin.perception import SimWristCamera  # noqa: E402
from xarm5_twin.robot import VirtualXArm  # noqa: E402
from xarm5_twin.scene import (available_kinds, build_cell, default_parts, find_meshes, full_parts,  # noqa: E402
                              parse_parts, random_parts, relocate_parts)
from xarm5_twin.sorting import SortingCell  # noqa: E402


# ----------------------------------------------------------------------------- helpers
POSE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
POSE_NAMES = ("INSPECTION_POSITION", "PARALLEL_POSITION", "BIN_GOOD_HIGH", "BIN_GOOD_LOW",
              "BIN_DEFECT_HIGH", "BIN_DEFECT_LOW")


def apply_overrides(items: list[str], known_kinds: list[str]) -> None:
    """--set rectangle.z_grasp=20 | --set BIN_DEFECT_HIGH.z=400 (mm / deg).

    For a new object, --set hexnut.gripper_pos=380 creates its grasp entry.
    """
    for item in items:
        key, _, value = item.partition("=")
        name, _, field = key.partition(".")
        if name in POSE_NAMES and field in POSE_FIELDS:
            i = POSE_FIELDS.index(field)
            pose = list(getattr(C, name))
            pose[i] = float(value) if i < 3 else math.radians(float(value))
            setattr(C, name, pose)
            print(f"override: {name}.{field} = {float(value)}")
            continue
        if field not in C.DEFAULT_GRASP_CONFIG or name not in known_kinds:
            raise SystemExit(f"--set: unknown key '{key}'. Use <object>.<field> with object in {known_kinds} "
                             f"and field in {list(C.DEFAULT_GRASP_CONFIG)}, or <POSE>.<x|y|z|roll|pitch|yaw> "
                             f"with POSE in {list(POSE_NAMES)}")
        if name not in C.GRASP_CONFIGS:
            C.GRASP_CONFIGS[name] = dict(C.DEFAULT_GRASP_CONFIG)
            print(f"new grasp entry for '{name}' (starting from DEFAULT_GRASP_CONFIG)")
        C.GRASP_CONFIGS[name][field] = float(value)
        print(f"override: GRASP_CONFIGS['{name}']['{field}'] = {float(value)}")


class VideoWriter:
    """Renders the overview camera + perception picture-in-picture + HUD for every recorded frame.

    Frames are streamed to ffmpeg (mp4) so long recordings do not fill memory. The PiP shows the
    live wrist camera until the first detection, then the annotated detection view (masks,
    estimated 3-D boxes and errors). Translucent boxes in the main view mark where perception
    thinks each part is (cyan = GOOD, red = DEFECT).
    """

    def __init__(self, model, path: Path, width: int, height: int, fps: float, camera: str,
                 playback_speed: float = 1.0):
        self.path, self.fps = path, fps
        self.main = mujoco.Renderer(model, height, width)
        self.pip_w, self.pip_h = width // 3, height // 3
        self.pip = mujoco.Renderer(model, self.pip_h, self.pip_w)
        self.camera = camera
        self.cell: SortingCell | None = None
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.count = 0
        self.gif_frames: list[np.ndarray] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.out_fps = fps * playback_speed
        self.writer = None
        if self.path.suffix.lower() != ".gif":
            import imageio.v2 as iio2
            self.writer = iio2.get_writer(self.path, fps=self.out_fps, codec="libx264", quality=7,
                                          pixelformat="yuv420p", ffmpeg_params=["-preset", "veryfast"])

    def _ghosts(self, scn) -> None:
        for T, ext, defect in list(self.cell.ghosts.values()):
            if scn.ngeom >= scn.maxgeom:
                break
            rgba = np.array([1.0, 0.25, 0.2, 0.35] if defect else [0.2, 0.9, 1.0, 0.35], dtype=np.float32)
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(ext) / 2 + 0.001,
                                T[:3, 3], T[:3, :3].flatten(), rgba)
            scn.ngeom += 1

    def __call__(self, model, data):
        self.main.update_scene(data, camera=self.camera, scene_option=self.opt)
        if self.cell is not None:
            self._ghosts(self.main.scene)
        frame = cv2.cvtColor(self.main.render(), cv2.COLOR_RGB2BGR)
        annotated = self.cell.last_annotated if self.cell is not None else None
        if annotated is not None:
            pip = cv2.cvtColor(cv2.resize(annotated, (self.pip_w, self.pip_h), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_RGB2BGR)
            pip_label = "perception: masks + estimated poses"
        else:
            self.pip.update_scene(data, camera="wrist_d435i", scene_option=self.opt)
            pip = cv2.cvtColor(self.pip.render(), cv2.COLOR_RGB2BGR)
            sx, sy = self.pip_w / C.IMAGE_WIDTH, self.pip_h / C.IMAGE_HEIGHT
            cv2.rectangle(pip, (int(C.ROI["x_min"] * sx), int(C.ROI["y_min"] * sy)),
                          (int(C.ROI["x_max"] * sx), int(C.ROI["y_max"] * sy)), (0, 255, 255), 1)
            pip_label = "wrist D435i (sim)"
        h, w = frame.shape[:2]
        m = 12
        y0 = h - self.pip_h - m
        frame[y0:y0 + self.pip_h, w - self.pip_w - m:w - m] = pip
        cv2.rectangle(frame, (w - self.pip_w - m - 1, y0 - 1), (w - m, y0 + self.pip_h), (255, 255, 255), 1)
        s = h / 720
        put = lambda txt, y, col=(255, 255, 255), sc=0.6: cv2.putText(  # noqa: E731
            frame, txt, (int(16 * s), int(y * s)), cv2.FONT_HERSHEY_SIMPLEX, sc * s, col, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.rectangle(frame, (w - self.pip_w - m, y0 + self.pip_h - int(26 * s)), (w - m - 1, y0 + self.pip_h - 1),
                      (30, 30, 30), -1)
        cv2.putText(frame, pip_label, (w - self.pip_w - m + 6, y0 + self.pip_h - int(8 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (255, 255, 255), 1, cv2.LINE_AA)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (int(600 * s), int(178 * s)), (30, 30, 30), -1)
        frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        put("xArm5 quality-sorting cell  |  MuJoCo digital twin", 32, sc=0.62)
        if self.cell is not None:
            put(self.cell.status, 64, (120, 230, 255))
            put(f"GOOD bin: {self.cell.counts['GOOD']}   DEFECT bin: {self.cell.counts['DEFECT']}", 94, (140, 255, 140))
            last = self.cell.report.outcomes[-1] if self.cell.report.outcomes else None
            if last is not None and last.pos_err_mm is not None:
                put(f"last pose estimate error: {last.pos_err_mm:.1f} mm / {last.rot_err_deg:.1f} deg", 124,
                    (220, 220, 220), sc=0.5)
        put(f"t = {data.time:5.1f} s (simulated)", 154, (200, 200, 200), sc=0.5)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.writer is not None:
            self.writer.append_data(rgb)
        else:
            self.gif_frames.append(rgb)
        self.count += 1

    def save(self, playback_speed: float = 1.0) -> None:
        if self.writer is not None:
            self.writer.close()
        else:
            import imageio.v3 as iio
            iio.imwrite(self.path, self.gif_frames, duration=1000.0 / self.out_fps, loop=0)
        print(f"saved {self.count} frames -> {self.path}")


class ViewerClosed(Exception):
    pass


class ViewerSync:
    """Interactive MuJoCo window that the simulation drives in (scaled) real time.

    Overlays: the wrist-camera detection image (bottom-right), a status panel (top-left) and
    translucent boxes where perception *thinks* each part is (cyan = GOOD, red = DEFECT).
    """

    def __init__(self, model, data, speed: float = 1.0):
        import mujoco.viewer
        self.speed = max(speed, 0.05)
        self.viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        with self.viewer.lock():
            cam = self.viewer.cam  # same framing as the "overview" scene camera
            cam.lookat[:] = [0.24, 0.0, 0.2]
            cam.distance, cam.azimuth, cam.elevation = 1.25, -146.6, -27.0
        self.t0_wall, self.t0_sim = time.time(), data.time
        self.cell: SortingCell | None = None
        self._img_key, self._img_t, self._txt_t = None, 0.0, 0.0

    def _overlays(self) -> None:
        v, cell = self.viewer, self.cell
        with v.lock():
            scn = v.user_scn
            scn.ngeom = 0
            for T, ext, defect in list(cell.ghosts.values()):
                if scn.ngeom >= scn.maxgeom:
                    break
                rgba = np.array([1.0, 0.25, 0.2, 0.35] if defect else [0.2, 0.9, 1.0, 0.35], dtype=np.float32)
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(ext) / 2 + 0.001,
                                    T[:3, 3], T[:3, :3].flatten(), rgba)
                scn.ngeom += 1
        now = time.time()
        img = cell.last_annotated
        vp = getattr(v, "viewport", None)
        if img is not None and vp is not None and hasattr(v, "set_images") and \
                (id(img) != self._img_key or now - self._img_t > 0.5):
            w = max(240, min(560, vp.width // 3))
            h = int(w * img.shape[0] / img.shape[1])
            small = np.ascontiguousarray(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA))
            v.set_images((mujoco.MjrRect(max(0, vp.width - w - 10), 10, w, h), small))
            self._img_key, self._img_t = id(img), now
        if hasattr(v, "set_texts") and now - self._txt_t > 0.2:
            last = cell.report.outcomes[-1] if cell.report.outcomes else None
            err = (f"{last.pos_err_mm:.1f} mm / {last.rot_err_deg:.1f} deg"
                   if last is not None and last.pos_err_mm is not None else "-")
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         "Status\nGOOD bin\nDEFECT bin\nLast pose error",
                         f"{cell.status}\n{cell.counts['GOOD']}\n{cell.counts['DEFECT']}\n{err}"))
            self._txt_t = now

    def __call__(self, model, data):
        if not self.viewer.is_running():
            raise ViewerClosed
        if self.cell is not None:
            self._overlays()
        self.viewer.sync()
        lag = (data.time - self.t0_sim) / self.speed - (time.time() - self.t0_wall)
        if lag > 0:
            time.sleep(lag)


def make_cell(parts, hook=None, frame_rate=30.0, cam_size=(1280, 720), mesh_dir=None,
              perception="estimate", depth_noise=True, seed=0):
    model = build_cell(parts, mesh_dir=mesh_dir)
    data = mujoco.MjData(model)
    robot = VirtualXArm(model, data, frame_hook=hook, frame_rate=frame_rate)
    robot.reset_to(C.INSPECTION_POSITION)
    robot.set_gripper_position(C.GRIPPER_OPEN)
    camera = SimWristCamera(model, *cam_size)
    estimator = None
    if perception == "estimate":
        from xarm5_twin.pose_estimation import DepthNoise, ModelPoseEstimator
        estimator = ModelPoseEstimator(camera, noise=DepthNoise() if depth_noise else None, seed=seed)
    return model, data, robot, SortingCell(model, data, robot, camera, parts, estimator=estimator)


# ----------------------------------------------------------------------------- modes
def choose_parts(args, rng):
    if args.parts:
        return parse_parts(args.parts)
    if args.scenario == "random" or args.kinds:
        kinds = args.kinds.split(",") if args.kinds else None
        return random_parts(rng, n=args.n_parts or (len(kinds) if kinds else 3), kinds=kinds)
    return full_parts() if args.scenario == "full" else default_parts()


def print_outcomes(outcomes, report) -> None:
    print("\nPart        truth   predicted  final bin   result   time")
    for o in outcomes:
        res = "OK" if o.sorted_correctly else ("MIS-SORT" if o.final_bin in ("GOOD", "DEFECT") else "MISSED")
        print(f"{o.kind:10s}  {o.label:6s}  {o.predicted:9s}  {o.final_bin:10s}  {res:8s} {o.motion_time_s:5.1f}s")
    print(f"\nCycle: {report.cycle_time_s:.1f} s simulated ({report.wall_time_s:.1f} s wall)")


def run_single(args) -> None:
    rng = random.Random(args.seed)
    parts = choose_parts(args, rng)
    model, data, robot, cell = make_cell(parts, frame_rate=args.fps, mesh_dir=args.mesh_dir,
                                         perception=args.perception, depth_noise=not args.no_depth_noise,
                                         seed=args.seed)
    writer = viewer = None
    if args.record:
        writer = VideoWriter(model, Path(args.record), args.width, args.height, args.fps, args.camera,
                             playback_speed=args.playback_speed)
        writer.cell = cell
        robot.frame_hook = writer
    elif args.viewer:
        viewer = ViewerSync(model, data, speed=args.speed)
        viewer.cell = cell
        robot.frame_hook = viewer
        robot.frame_period = 1.0 / 60.0
        print("Viewer: drag = rotate, right-drag = move, scroll = zoom, Tab = panels. "
              "Close the window or press Ctrl+C here to quit.")
    robot._next_frame_t = data.time

    cycles = args.cycles if args.cycles > 0 else (10 ** 9 if viewer else 1)
    try:
        for i in range(cycles):
            if i > 0:
                relocate_parts(model, data, parts, rng)
                robot.wait(0.3)
                print(f"\n========== cycle {i + 1} ==========")
            n_before = len(cell.report.outcomes)
            log_before = len(cell.report.log)
            report = cell.run_cycle(rng, pose_noise_mm=args.pose_noise_mm, flip_label_prob=args.flip_label_prob)
            print("\n".join(report.log[log_before:]))
            print_outcomes(report.outcomes[n_before:], report)
        if viewer is not None:
            print("\nDone. The window stays open: you can still move the camera or drag parts "
                  "(double-click a part, then Ctrl + right-drag). Close it or press Ctrl+C to quit.")
            while True:
                robot.wait(0.05)
    except ViewerClosed:
        print("Viewer closed.")
        return
    except KeyboardInterrupt:  # Ctrl+C in the terminal
        print("\nStopped (Ctrl+C).", flush=True)
        if viewer is not None:
            # The viewer renders on its own thread; tearing it down mid-frame makes GLFW/X11
            # print errors, so end the process directly (the window closes with it).
            os._exit(0)
        return

    if args.save_wrist:
        Path(args.save_wrist).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.save_wrist, cv2.cvtColor(cell.last_annotated, cv2.COLOR_RGB2BGR))
        print(f"saved wrist detection view -> {args.save_wrist}")
    if args.json:
        payload = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                   for k, v in cell.last_detections.items()}
        Path(args.json).write_text(json.dumps({
            "transformed_detected_objects": payload,
            "outcomes": [o.__dict__ for o in report.outcomes],
            "cycle_time_s": report.cycle_time_s,
        }, indent=2))
        print(f"saved report -> {args.json}")
    if writer is not None:
        writer.save(args.playback_speed)


def run_trials(args) -> None:
    rng = random.Random(args.seed)
    rows = []
    t_wall = time.time()
    for i in range(args.trials):
        parts = choose_parts(args, rng)
        _, _, _, cell = make_cell(parts, cam_size=(1280, 720) if args.perception == "estimate" else (640, 360),
                                  mesh_dir=args.mesh_dir, perception=args.perception,
                                  depth_noise=not args.no_depth_noise, seed=args.seed + i)
        rep = cell.run_cycle(rng, pose_noise_mm=args.pose_noise_mm, flip_label_prob=args.flip_label_prob)
        rows.extend(rep.outcomes)
        ok = sum(o.sorted_correctly for o in rep.outcomes)
        print(f"trial {i + 1:3d}/{args.trials}: {ok}/{len(rep.outcomes)} sorted correctly")
    n = len(rows)
    picked = [o for o in rows if o.final_bin in ("GOOD", "DEFECT")]
    print("\n================ Monte-Carlo summary ================")
    print(f"parts attempted        : {n}")
    print(f"pick-and-place success : {len(picked) / max(n, 1):.1%}  (part ended in a bin)")
    print(f"sorted into right bin  : {sum(o.sorted_correctly for o in rows) / max(n, 1):.1%}")
    if rows:
        print(f"motion time per part   : {statistics.mean(o.motion_time_s for o in rows):.1f} s (sim)")
    pe = [o.pos_err_mm for o in rows if o.pos_err_mm is not None]
    if pe:
        re_ = [o.rot_err_deg for o in rows if o.rot_err_deg is not None]
        print(f"pose estimation error  : {statistics.mean(pe):.1f} mm mean, {np.percentile(pe, 95):.1f} mm p95; "
              f"{statistics.mean(re_):.1f} deg mean, {np.percentile(re_, 95):.1f} deg p95")
    for kind in sorted({o.kind for o in rows}):
        ks = [o for o in rows if o.kind == kind]
        if ks:
            print(f"  {kind:9s}: {sum(o.final_bin in ('GOOD', 'DEFECT') for o in ks)}/{len(ks)} picked")
    print(f"wall time: {time.time() - t_wall:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=["full", "default", "random"], default="full",
                    help="full = GOOD + DEFECT of every part (6); default = the 3-part thesis demo; random")
    ap.add_argument("--parts", nargs="+", metavar="NAME@X,Y[,YAW][:LABEL]",
                    help="explicit layout in mm, e.g. cube@235,70 hexnut@300,120,0:DEFECT")
    ap.add_argument("--kinds", help="comma-separated objects for random layouts, e.g. cube,hexnut")
    ap.add_argument("--n-parts", type=int, default=0, help="parts per random layout")
    ap.add_argument("--mesh-dir", help="folder with <name>/<name>.obj meshes (default: perception/demo_data)")
    ap.add_argument("--list-objects", action="store_true", help="list known objects and exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=0, help="run N headless cycles and print statistics")
    ap.add_argument("--record", help="write a video (.mp4 or .gif)")
    ap.add_argument("--camera", default="overview", help="scene camera for the video (overview|front|side)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0, help="frames captured per simulated second")
    ap.add_argument("--playback-speed", type=float, default=1.0, help="e.g. 2 = video plays at 2x")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer speed, e.g. 2 = twice real time")
    ap.add_argument("--cycles", type=int, default=0,
                    help="sorting cycles; parts are put back at new spots between cycles "
                         "(default: 1, or endless with --viewer)")
    ap.add_argument("--perception", choices=["estimate", "truth"], default="estimate",
                    help="estimate = 6-DoF pose from simulated depth (default); truth = simulator's exact pose")
    ap.add_argument("--no-depth-noise", action="store_true", help="perfect depth instead of D435-style noise")
    ap.add_argument("--pose-noise-mm", type=float, default=0.0, help="extra std-dev of XY detection noise")
    ap.add_argument("--flip-label-prob", type=float, default=0.0, help="probability of a wrong GOOD/DEFECT label")
    ap.add_argument("--set", action="append", default=[], metavar="PART.KEY=VALUE",
                    help="override a grasp parameter, e.g. rectangle.z_grasp=20")
    ap.add_argument("--tuned", action="store_true",
                    help="apply the changes the twin recommends (cell_config.TUNED_OVERRIDES)")
    ap.add_argument("--save-wrist", help="save the annotated wrist-camera detection image (.png)")
    ap.add_argument("--json", help="save detections (same schema as /transformed_detected_objects) + outcomes")
    args = ap.parse_args()

    kinds = available_kinds(args.mesh_dir)
    if args.list_objects:
        meshes = find_meshes(args.mesh_dir)
        for k in kinds:
            src = "primitive" if k in C.PARTS else str(meshes[k])
            cfg = "yes" if k in C.GRASP_CONFIGS else "no (uses DEFAULT_GRASP_CONFIG)"
            print(f"{k:12s} grasp config: {cfg:32s} {src}")
        return
    apply_overrides((C.TUNED_OVERRIDES if args.tuned else []) + args.set, kinds)
    if args.trials > 0:
        run_trials(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
