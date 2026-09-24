"""The processing stages the web app offers, and the code that runs a selection of them.

Every stage is independently selectable. Rather than forcing prerequisites, each stage takes the
best input available: segmentation works on the cropped core if cropping ran and on the upload
otherwise, the colour record prefers the segmented core, and so on.
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")  # the colour record renders a chart inside a worker thread

import cv2
import matplotlib.pyplot as plt
import numpy as np

import coreclean
from coreclean import orientation, patching, pipeline, threshold, visualisation

from . import jobs

#: directory inside a job's workspace holding the files offered for download
OUTPUT_DIR = "OUT"
#: patch results for the confidence map, alongside the cut-out results in PATCHRESULT
GREY_PATCHES_DIR = "GREYRESULT"

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


class StageError(RuntimeError):
    """a stage could not run, with a message worth showing the user"""


def model_status(model_path: str) -> dict:
    """describe whether a checkpoint can actually be loaded
    Returns a dict with 'available' and a human-readable 'detail'.
    """
    if not model_path:
        return {"available": False, "detail": "no model path configured"}
    if not os.path.exists(model_path):
        return {"available": False, "detail": f"{model_path} does not exist"}
    try:
        with open(model_path, "rb") as handle:
            head = handle.read(len(LFS_POINTER_PREFIX))
    except OSError as error:
        return {"available": False, "detail": f"{model_path} could not be read: {error}"}
    if head == LFS_POINTER_PREFIX:
        return {"available": False,
                "detail": f"{model_path} is a Git LFS pointer, not weights; run 'git lfs pull'"}
    return {"available": True, "detail": os.path.basename(model_path)}


# --------------------------------------------------------------------------------------- stages

def _working_image(base: str, job_options: dict) -> str:
    """the directory holding the image later stages should work from

    make_patches and stitch_patches both read NO_BG, so whichever image is current is placed there
    regardless of whether cropping actually ran.
    """
    return coreclean.stage_dir("NO_BG", base)


def stage_crop(base, options, report):
    """background removal"""
    report("cropping the core", 0.1)
    coreclean.remove_background(base, edge_pixels=options["edge_pixels"],
                               core_end_pixels=options["core_end_pixels"])
    source = os.listdir(coreclean.stage_dir("NO_BG", base))
    if not source:
        raise StageError("background removal produced no image")
    shutil.copy(os.path.join(coreclean.stage_dir("NO_BG", base), source[0]),
                os.path.join(base, OUTPUT_DIR, "01_cropped.png"))
    return [jobs.Artifact("01_cropped.png", "Cropped core", "image", "crop")]


def stage_segment(base, options, report, also_confidence=False):
    """patch, run the model, and stitch the cut-out back together"""
    patch_size = options["patch_size"]
    report("cutting patches", 0.1)
    coreclean.make_patches(base, patch_size=patch_size)

    grey_dir = coreclean.stage_dir(GREY_PATCHES_DIR, base) if also_confidence else None
    if grey_dir:
        os.makedirs(grey_dir, exist_ok=True)

    def on_progress(done, total):
        report(f"segmenting patch {done} of {total}", 0.15 + 0.7 * (done / max(total, 1)))

    pipeline.run_model(
        patches_path=coreclean.stage_dir("PATCHES", base),
        save_path=coreclean.stage_dir("PATCHRESULT", base),
        greyscale_path=grey_dir,
        model_path=options["model_path"],
        patch_size=patch_size,
        kernel_size=options["kernel_size"],
        batch_size=options["batch_size"],
        progress=on_progress,
    )

    report("stitching the core", 0.9)
    coreclean.stitch_patches(base, patch_size=patch_size)
    stitched = os.listdir(coreclean.stage_dir("STITCHED", base))
    if not stitched:
        raise StageError("segmentation produced no stitched core")
    shutil.copy(os.path.join(coreclean.stage_dir("STITCHED", base), stitched[0]),
                os.path.join(base, OUTPUT_DIR, "02_segmented.png"))
    artifacts = [jobs.Artifact("02_segmented.png", "Segmented core (disturbance transparent)",
                              "image", "segment")]

    if grey_dir:
        grey_out = os.path.join(base, "GREYSTITCHED")
        patching.restitch_images(originals_path=_working_image(base, options),
                                 patches_path=grey_dir, out_path=grey_out, patch_size=patch_size)
        produced = os.listdir(grey_out)
        if produced:
            shutil.copy(os.path.join(grey_out, produced[0]),
                        os.path.join(base, OUTPUT_DIR, "03_confidence.png"))
            artifacts.append(jobs.Artifact("03_confidence.png", "Disturbance confidence map",
                                          "image", "confidence"))
    return artifacts


def stage_colour(base, options, report):
    """downcore L*a*b* record, from the segmented core if there is one"""
    report("measuring the colour record", 0.2)
    segmented = os.path.join(base, OUTPUT_DIR, "02_segmented.png")
    if os.path.exists(segmented):
        source_dir = os.path.join(base, "COLOUR_IN")
        os.makedirs(source_dir, exist_ok=True)
        shutil.copy(segmented, os.path.join(source_dir, "core.png"))
    else:
        source_dir = _working_image(base, options)

    frame = visualisation.colour_from_composite(source_dir)
    if frame.empty:
        raise StageError("the colour record came out empty; the core may have no readable pixels")

    csv_path = os.path.join(base, OUTPUT_DIR, "04_colour_record.csv")
    frame.to_csv(csv_path, index=False)

    report("plotting the colour record", 0.7)
    sample = cv2.imread(os.path.join(source_dir, os.listdir(source_dir)[0]), cv2.IMREAD_UNCHANGED)
    layout = orientation.describe(sample) if sample is not None else ""

    figure, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    depth = np.arange(len(frame))
    for axis, (channel, sd, label) in zip(axes, [("Lstar", "sdL", "L*"), ("a", "sdA", "a*"), ("b", "sdB", "b*")]):
        axis.plot(depth, frame[channel], linewidth=0.8, color="#1f3b73")
        axis.fill_between(depth, frame[channel] - frame[sd], frame[channel] + frame[sd],
                          alpha=0.25, color="#1f3b73", linewidth=0)
        axis.set_ylabel(label)
    axes[-1].set_xlabel("pixels along the core")
    axes[0].set_title("Downcore colour record, shaded by one standard deviation across the core"
                      + (f"\n{layout}" if layout else ""))
    figure.tight_layout()
    chart = os.path.join(base, OUTPUT_DIR, "04_colour_record.png")
    figure.savefig(chart, dpi=120)
    plt.close(figure)

    return [jobs.Artifact("04_colour_record.png", "Colour record chart", "image", "colour"),
            jobs.Artifact("04_colour_record.csv", "Colour record data", "table", "colour")]


def stage_threshold(base, options, report):
    """the non-CNN thresholding baseline, for comparison"""
    report("running the threshold baseline", 0.3)
    working = _working_image(base, options)
    names = os.listdir(working)
    if not names:
        raise StageError("no image available for the threshold baseline")

    image = cv2.imread(os.path.join(working, names[0]), cv2.IMREAD_UNCHANGED)
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else image
    mask = threshold.remove_low_intensity_pixels(bgr, threshold_sd=options["threshold_sd"],
                                                plot=False)

    cut_out = np.dstack([bgr, np.where(mask, 255, 0).astype(np.uint8)])
    out = os.path.join(base, OUTPUT_DIR, "05_threshold_baseline.png")
    cv2.imwrite(out, cut_out)

    artifacts = [jobs.Artifact("05_threshold_baseline.png",
                              f"Threshold baseline ({mask.mean() * 100:.1f}% kept)", "image", "threshold")]

    segmented_path = os.path.join(base, OUTPUT_DIR, "02_segmented.png")
    if os.path.exists(segmented_path):
        segmented = cv2.imread(segmented_path, cv2.IMREAD_UNCHANGED)
        if segmented is not None and segmented.shape[:2] == mask.shape:
            cnn_kept = segmented[:, :, 3] > 0
            intersection = np.logical_and(~cnn_kept, ~mask).sum()
            union = np.logical_or(~cnn_kept, ~mask).sum()
            iou = intersection / union if union else 1.0
            report(f"threshold vs CNN disturbance IoU {iou:.3f}", 0.9)
            artifacts[0] = jobs.Artifact(
                "05_threshold_baseline.png",
                f"Threshold baseline ({mask.mean() * 100:.1f}% kept, IoU {iou:.3f} vs the CNN)",
                "image", "threshold")
    return artifacts


#: the stages offered in the UI, in the order they run
STAGES = [
    {"id": "crop", "label": "Background removal",
     "detail": "Crop the tray and background away with multi-otsu thresholding.",
     "needs_model": False},
    {"id": "segment", "label": "Segmentation",
     "detail": "Patch the core, run the CNN, and stitch a cut-out with disturbance made transparent.",
     "needs_model": True},
    {"id": "confidence", "label": "Confidence map",
     "detail": "Per-pixel disturbance probability. Free when combined with segmentation, which shares the forward pass.",
     "needs_model": True},
    {"id": "colour", "label": "Colour record",
     "detail": "Downcore L*a*b* means and standard deviations, as a chart and a CSV.",
     "needs_model": False},
    {"id": "threshold", "label": "Threshold baseline",
     "detail": "The simple non-CNN method, with its IoU against the CNN when both are selected.",
     "needs_model": False},
]

STAGE_IDS = tuple(stage["id"] for stage in STAGES)

DEFAULT_OPTIONS = {
    "patch_size": coreclean.PATCH_SIZE,
    "kernel_size": 5,
    "batch_size": 16,
    "edge_pixels": 200,
    "core_end_pixels": 0,
    "threshold_sd": 1.5,
    "model_path": coreclean.MODEL_PATH,
}


def run_job(store: jobs.JobStore, job_id: str, base: str, options: dict) -> None:
    """run the selected stages of one job, recording progress in the store"""
    job = store.get(job_id)
    if job is None:
        return
    selected = [stage for stage in STAGES if stage["id"] in job.stages]
    artifacts: list[jobs.Artifact] = []
    os.makedirs(os.path.join(base, OUTPUT_DIR), exist_ok=True)

    # segmentation and the confidence map share one pass, so they are driven together
    wants_segment = "segment" in job.stages
    wants_confidence = "confidence" in job.stages
    runnable = [stage for stage in selected if stage["id"] != "confidence"]
    if wants_confidence and not wants_segment:
        runnable.append(next(stage for stage in STAGES if stage["id"] == "segment"))
        runnable.sort(key=lambda stage: STAGE_IDS.index(stage["id"]))

    store.update(job_id, status=jobs.RUNNING, message="starting", fraction=0.0)
    total = max(len(runnable), 1)

    try:
        for position, stage in enumerate(runnable):
            def report(message, within_stage, position=position, stage=stage):
                store.update(job_id, stage=stage["label"], message=message,
                             fraction=(position + min(max(within_stage, 0.0), 1.0)) / total)

            if stage["id"] == "crop":
                artifacts += stage_crop(base, options, report)
            elif stage["id"] == "segment":
                produced = stage_segment(base, options, report, also_confidence=wants_confidence)
                # drop the cut-out again if only the confidence map was asked for
                if not wants_segment:
                    produced = [a for a in produced if a.stage != "segment"]
                artifacts += produced
            elif stage["id"] == "colour":
                artifacts += stage_colour(base, options, report)
            elif stage["id"] == "threshold":
                artifacts += stage_threshold(base, options, report)

            store.update(job_id, artifacts=tuple(artifacts), fraction=(position + 1) / total)

        store.update(job_id, status=jobs.DONE, stage="", message="finished",
                     fraction=1.0, artifacts=tuple(artifacts))
    except Exception as error:  # a stage failing must mark the job, not kill the worker thread
        store.update(job_id, status=jobs.ERROR, message=f"{type(error).__name__}: {error}",
                     artifacts=tuple(artifacts))


def prepare_workspace(base: str, upload_name: str, upload_bytes: bytes, stages: tuple[str, ...]) -> None:
    """lay out a job's working directories and put the uploaded core where the first stage expects it

    The upload also goes into NO_BG when cropping is not selected, because the later stages read
    their input from there.
    """
    coreclean.setup_directories(base)
    os.makedirs(os.path.join(base, OUTPUT_DIR), exist_ok=True)

    name = "core" + (os.path.splitext(upload_name)[1] or ".png")
    with open(os.path.join(coreclean.stage_dir("TO_PROCESS", base), name), "wb") as handle:
        handle.write(upload_bytes)

    if "crop" not in stages:
        shutil.copy(os.path.join(coreclean.stage_dir("TO_PROCESS", base), name),
                    os.path.join(coreclean.stage_dir("NO_BG", base), name))
