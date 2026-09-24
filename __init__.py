"""The coreclean package uses deep learning based methods for segmentation of core images.

Uses the openCV module for most of the image manipulation. numpy is used for matrix operations and
matplotlib for visualisations.

Todo:
    arbitrary classes in background_removal
    strange patch sizes in patching
"""
import os

import cv2
import torch

from . import background_removal
from . import chronology
from . import file_utils
from . import orientation
from . import patching
from . import pipeline
from . import seg_utils
from . import segmentation
from . import threshold
from . import training
from . import visualisation

__all__ = [
    "background_removal",
    "chronology",
    "file_utils",
    "orientation",
    "patching",
    "pipeline",
    "seg_utils",
    "segmentation",
    "threshold",
    "training",
    "visualisation",
    "MODEL_PATH",
    "setup_directories",
    "remove_background",
    "make_patches",
    "process_patches",
    "stitch_patches",
]

MODEL_PATH = "model.pth"


#: the working directories of the pipeline, in the order the stages use them
STAGE_DIRECTORIES = ("TO_PROCESS", "NO_BG", "PATCHES", "PATCHRESULT", "STITCHED")

#: default length of the square patches fed to the model
PATCH_SIZE = 256


def stage_dir(name: str, base: str = ".") -> str:
    """the path of one pipeline directory beneath base
    Params:
        name (str) : one of STAGE_DIRECTORIES
        base (str) : directory holding this run's working directories
    """
    return os.path.join(base, name)


def setup_directories(base: str = "."):
    """create the pipeline's working directories beneath base
    Params:
        base (str) : directory to create them in; the current directory by default, or a
            per-run directory when several cores are processed independently
    """
    for directory in STAGE_DIRECTORIES:
        os.makedirs(stage_dir(directory, base), exist_ok=True)

def remove_background(base: str = ".", edge_pixels: int = 200, core_end_pixels: int = 0):
    """
    Remove the background from images in the TO_PROCESS directory and save them to the NO_BG directory.

    edge_pixels and core_end_pixels are exposed because trimming more than the core measures
    raises; a small or already-cropped core wants a smaller trim than the 200 px default.
    """
    source = stage_dir("TO_PROCESS", base)
    for image_file in os.listdir(source):
        image = cv2.imread(os.path.join(source, image_file), cv2.IMREAD_UNCHANGED)
        no_background = background_removal.auto_crop(image, edge_pixels=edge_pixels,
                                                    core_end_pixels=core_end_pixels)
        file_utils.save_image(no_background, os.path.join(stage_dir("NO_BG", base), image_file))

def make_patches(base: str = ".", patch_size: int = PATCH_SIZE):
    """
    Create patches from images in the NO_BG directory and save them to the PATCHES directory.
    """
    source = stage_dir("NO_BG", base)
    for image_file in os.listdir(source):
        image = cv2.imread(os.path.join(source, image_file), cv2.IMREAD_UNCHANGED)
        patches = patching.patch_image(image, patch_size=patch_size)
        file_utils.save_images(patches, os.path.join(stage_dir("PATCHES", base), image_file) + "-")

def process_patches(base: str = ".", model_path: str = MODEL_PATH, kernel_size: int = 5,
                    patch_size: int = PATCH_SIZE, batch_size: int = 100, output_greyscale: bool = False):
    """
    Run the model over the patches in PATCHES and write the results to PATCHRESULT.

    kernel_size has to match the checkpoint being loaded, so it is a parameter rather than fixed.
    """
    pipeline.run_model(patches_path=stage_dir("PATCHES", base), save_path=stage_dir("PATCHRESULT", base),
                       model_path=model_path, patch_size=patch_size, kernel_size=kernel_size,
                       batch_size=batch_size, output_greyscale=output_greyscale)

def stitch_patches(base: str = ".", patch_size: int = PATCH_SIZE):
    """
    Reassemble the patches in PATCHRESULT into whole cores in STITCHED.
    """
    patching.restitch_images(originals_path=stage_dir("NO_BG", base), patches_path=stage_dir("PATCHRESULT", base),
                             out_path=stage_dir("STITCHED", base), patch_size=patch_size)


if __name__ == "__main__":
    # smoke test of the IoU metric with dummy data
    batch_size = 32
    for i in range(10):
        dummy_predictions = torch.ones((batch_size, 2, 128, 128))
        dummy_targets = torch.randint(0, 2, (batch_size, 128, 128))  # random binary ground truth masks

        iou_score = seg_utils.IoUmetric(dummy_predictions, dummy_targets)
        print(f"IoU Score: {iou_score}")
