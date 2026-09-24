"""Which way round a core section lies in its image.

Core photographs arrive both ways up: a whole section is usually stored lying on its side, so the
core runs along the image width, while single cropped sections are sometimes stored upright. Code
that trims the core's ends, or reads a property downcore, has to know which axis is which, and
several modules were previously assuming the horizontal case.

The convention here matches numpy indexing: axis 0 is rows (image height) and axis 1 is columns
(image width). The core runs along the *long* axis, and a cross-section spans the *across* axis.
"""
import cv2

#: the core runs top to bottom, down the rows
ROWS = 0
#: the core runs left to right, along the columns
COLUMNS = 1


def long_axis_of(height: int, width: int) -> int:
    """the axis a core of this shape runs along
    A square core is treated as horizontal, matching the rotation rule in chronology.get_core,
    which only rotates when the height strictly exceeds the width.
    Params:
        height (int) : extent down the rows
        width (int) : extent along the columns
    Returns:
        int : ROWS or COLUMNS
    """
    return ROWS if height > width else COLUMNS


def long_axis(image: cv2.typing.MatLike) -> int:
    """the axis this core image runs along; see long_axis_of"""
    return long_axis_of(image.shape[0], image.shape[1])


def across_axis(image: cv2.typing.MatLike) -> int:
    """the axis a cross-section of this core spans"""
    return 1 - long_axis(image)


def is_vertical(image: cv2.typing.MatLike) -> bool:
    """whether the core runs down the image rather than across it"""
    return long_axis(image) == ROWS


def describe(image: cv2.typing.MatLike) -> str:
    """a short human-readable description, for logs and chart labels"""
    if is_vertical(image):
        return f"vertical core, {image.shape[0]} px downcore by {image.shape[1]} px across"
    return f"horizontal core, {image.shape[1]} px downcore by {image.shape[0]} px across"
