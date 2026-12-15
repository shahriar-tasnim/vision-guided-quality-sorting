"""Learned (GOOD-only) defect detection for the vision-guided quality sorting cell.

canonical    pose-normalised top views from RGB-D + FoundationPose pose + CAD mesh
logger       dataset writer used by the perception node and the twin generator
detector     PatchCore / AnomalyDINO-style patch kNN models and the fused InspectionModel
train        fit models from GOOD parts (python -m learned_inspection.train)
evaluate     metrics on labelled parts, threshold fitting (python -m learned_inspection.evaluate)
node_hooks   the four calls the perception node makes
twin_synth   synthetic GOOD/DEFECT data from the MuJoCo twin with real geometric defects
"""
