"""
file_utils module allows saving of images and manipulation of directories for patches etc
"""
import os

import cv2
import natsort
import tqdm
from tifffile import TiffFile

def read_image(path: str, head: int = -1) -> list[cv2.typing.MatLike]:
    """read image from path"""
    if os.path.isdir(path):
        listpaths = os.listdir(path)
        listpaths = natsort.natsorted(listpaths)

        images = list()
        for i, imagepath in enumerate(listpaths):
            if imagepath.endswith((".tif", ".tiff")):
                images.append(tif2png(os.path.join(path, imagepath)))
            else:
                images.append(cv2.imread(os.path.join(path, imagepath), cv2.IMREAD_UNCHANGED))
            if i + 1 >= head and head != -1:
                break
        return images
    if path.endswith((".tif", ".tiff")):
        return [tif2png(path)]
    return [cv2.imread(path, cv2.IMREAD_UNCHANGED)]

class ImageReader:
    """ImageReader class to read images from a directory"""
    def __init__(self, path: str):
        self.path = path
        self.listpaths = os.listdir(path)
        self.listpaths = natsort.natsorted(self.listpaths)
        self.index = 0

    def __iter__(self):
        self.index = 0
        return self

    def __len__(self):
        return len(self.listpaths)

    def get_paths(self):
        """get paths of images"""
        return self.listpaths

    def __next__(self):
        if self.index >= len(self.listpaths):
            raise StopIteration
        imagepath = self.listpaths[self.index]
        if imagepath.endswith((".tif", ".tiff")):
            image = tif2png(os.path.join(self.path, imagepath))
        else:
            image = cv2.imread(os.path.join(self.path, imagepath), cv2.IMREAD_UNCHANGED)
        self.index += 1
        return image, imagepath

def save_image(img: cv2.typing.MatLike, path: str) -> None:
    """save one image to exactly this path
    Params:
        img (cv2.typing.MatLike) : image to save
        path (str) : file to write, including the extension that picks the format
    Raises:
        OSError : if the image could not be written
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    # imwrite reports failure by returning False rather than raising, so an unwritable path or an
    # unrecognised extension would otherwise pass silently and look like a successful run
    if not cv2.imwrite(path, img):
        raise OSError(f"could not write image to {path!r}")

def save_images(imgs: list[cv2.typing.MatLike], prefix: str) -> None:
    """save several images as <prefix>0.png, <prefix>1.png, ...
    Params:
        imgs (list[cv2.typing.MatLike]) : images to save, in order
        prefix (str) : path prefix; the index and '.png' are appended to it
    """
    print(f"saving {prefix}")
    for i, img in tqdm.tqdm(enumerate(imgs)):
        save_image(img, f"{prefix}{i}.png")


def tif2png(path: str) -> cv2.typing.MatLike:
    """convert tif to png"""
    with TiffFile(path) as tif:
        image = tif.asarray()
    image = image.transpose(1, 0, 2)
    image = image[::-1, :, :]
    image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    return image
