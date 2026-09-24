"""patching module splits core sections into patches to be analysed with computer vision
"""
import os

import cv2
import numpy as np

from . import file_utils

def patch_origins(length: int, patch_size: int) -> list[int]:
    """start offsets of the patches covering one axis of an image
    The offsets step by patch_size, except that the last one is pulled back so that it ends
    flush with the edge. The final patch therefore overlaps its neighbour rather than leaving
    a strip of the core unpatched. Returns an empty list if the axis is shorter than one patch.
    Params:
        length (int) : length of the axis to cover
        patch_size (int) : length of square patches
    Returns:
        list[int] : patch start offsets, ascending
    """
    if length < patch_size:
        return []
    origins = list(range(0, length - patch_size + 1, patch_size))
    if origins[-1] + patch_size < length:
        origins.append(length - patch_size)
    return origins

def patch_image(image: cv2.typing.MatLike, patch_size: int = 128) -> list[cv2.typing.MatLike]:
    """splits large image into a list of patches of size patch_size, in row-major order
    The patches at the right and bottom edges overlap their neighbours so that the whole
    image is covered; see patch_origins.
    Params:
        image (cv2.typing.MatLike) : image to split into patches
        patch_size (int) : length of square patches
    Returns:
        list[cv2.typing.MatLike] : list of patches
    """
    patches = []
    for x in patch_origins(image.shape[0], patch_size):
        for y in patch_origins(image.shape[1], patch_size):
            patches.append(image[x:x+patch_size, y:y+patch_size])
    return patches

def restitch_images(originals_path: str, patches_path: str, patch_size: int = 128, out_path: str = './STITCHED') -> None:
    """restitches the patches of every original image and saves the results to out_path
    Params:
        originals_path (str) : path to original images
        patches_path (str) : path to patches
        patch_size (int) : length of square patches
        out_path (str) : directory to save the stitched images to
    """
    originals = file_utils.ImageReader(originals_path)

    for img, path in originals:
        stem = path.split('/')[-1]
        print(stem)

        listdir = os.listdir(patches_path)
        # patches are named '<original name>-<index>.png'; match the whole name so '1.png' does not pick up '11.png' patches
        files_with_stem = [f for f in listdir if f.startswith(stem + '-')]
        files_with_stem.sort(key=lambda f: int(f.split('-')[-1].split('.')[0]))
        patches = []
        for i in range(len(files_with_stem)):
            patch = file_utils.read_image(os.path.join(patches_path, files_with_stem[i]))
            if len(patch) > 0:
                patches.append(patch[0])
        print(out_path + '/' + stem)
        file_utils.save_image(restitch_image(img, patches, patch_size), out_path + '/' + stem)


def restitch_image(original: cv2.typing.MatLike, imgs: list[cv2.typing.MatLike], patch_size: int = 128) -> cv2.typing.MatLike:
    """restitches patches into a single image
    The patches are placed at the offsets patch_image cut them from, so the two stay in step.
    Where the overlapping edge patches meet their neighbour the edge patch wins, since the
    overlapping strip lies in its interior and is the better-contextualised prediction.
    Params:
        original (cv2.typing.MatLike) : original image to get shape from
        imgs (list[cv2.typing.MatLike]) : list of patches to stitch, in patch_image order
        patch_size (int) : length of square patches
    Returns:
        cv2.typing.MatLike : stitched image
    """
    stitched = np.zeros((original.shape[0], original.shape[1], 4), dtype=np.uint8)
    origins = [(x, y)
               for x in patch_origins(original.shape[0], patch_size)
               for y in patch_origins(original.shape[1], patch_size)]

    if len(imgs) != len(origins):
        print(f"warning: got {len(imgs)} patches but the image needs {len(origins)}; stitching what there is")

    for (x, y), img in zip(origins, imgs):
        stitched[x:x+patch_size, y:y+patch_size] = img
    return stitched


if __name__ == "__main__":
    restitch_images("./coreclean/Dataset/ls/", "./coreclean/Dataset/SEC/LAST", patch_size=256)
