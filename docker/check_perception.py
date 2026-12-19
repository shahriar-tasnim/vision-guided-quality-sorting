#!/usr/bin/env python3
"""Smoke test for the perception image: prints one line per component and exits non-zero on failure.

    docker compose --profile perception run --rm perception check
"""
import os
import sys
import traceback

sys.path[:0] = ["/opt/perception/FoundationPose", "/opt/perception/FoundationPose/nvdiffrast"]
ok = True


def step(name, fn):
    global ok
    try:
        info = fn()
        print(f"  OK    {name}" + (f"  ({info})" if info else ""))
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  FAIL  {name}: {e}")
        if os.environ.get("VERBOSE"):
            traceback.print_exc()


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("torch sees no GPU. Is the NVIDIA Container Toolkit installed? (docs/DOCKER.md)")
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"


def nvdiffrast_render():
    import torch
    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext()
    pos = torch.tensor([[[-1, -1, 0, 1], [1, -1, 0, 1], [0, 1, 0, 1]]], dtype=torch.float32, device="cuda")
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64, 64])
    return f"rasterised {int((rast[..., 3] > 0).sum())} px"


def foundationpose():
    import estimater  # noqa: F401  (imports Utils, mycpp, bundlesdf.mycuda, pytorch3d, warp, kornia)
    return "estimater, mycpp, mycuda, pytorch3d"


def ros():
    import rclpy  # noqa: F401
    from cv_bridge import CvBridge  # noqa: F401
    from vision_msgs.msg import Detection3DArray  # noqa: F401
    return f"RMW={os.environ.get('RMW_IMPLEMENTATION', 'default')}, ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}"


def opencv_gui():
    import cv2
    gui = "GUI" if "GTK" in cv2.getBuildInformation() or "QT" in cv2.getBuildInformation() else "no GUI"
    return f"OpenCV {cv2.__version__}, {gui}, DISPLAY={os.environ.get('DISPLAY') or 'not set'}"


def weights():
    missing = [p for p in ("FoundationPose/weights/2023-10-28-18-33-37", "FoundationPose/weights/2024-01-11-20-02-45",
                           "sam2.1_b.pt") if not os.path.exists(os.path.join("/opt/perception", p))]
    if missing:
        raise RuntimeError(f"missing {missing}. Run: docker compose --profile perception run --rm perception download-weights")
    return "FoundationPose refiner + scorer, SAM2.1-B"


def learned():
    import timm  # noqa: F401
    sys.path.insert(0, "/ws")
    import learned_inspection.canonical  # noqa: F401
    return f"timm {timm.__version__}"


print("Perception image check")
step("GPU / PyTorch", gpu)
step("nvdiffrast", nvdiffrast_render)
step("FoundationPose", foundationpose)
step("ROS 2 Humble", ros)
step("OpenCV", opencv_gui)
step("Weights", weights)
step("Learned inspection", learned)
print("All good." if ok else "Some checks failed (VERBOSE=1 for tracebacks).")
sys.exit(0 if ok else 1)
