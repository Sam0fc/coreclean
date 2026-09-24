""" background_removal module automatically crops using otsu thresholding.

Todo:
    arbitrary classes
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import tqdm
from skimage.filters import threshold_multiotsu

from . import file_utils
from . import orientation

def auto_crop(img: cv2.typing.MatLike, classes=3, edge_pixels=200, core_end_pixels=0, dilate_kernel=5, dilate_iter=10, erode_kernel=5, erode_iter=3, produce_vis=False) -> cv2.typing.MatLike:
    """ crops image to rectangle based on colour thresholds
    Params:
        img (cv2.typing.MatLike) : image to crop
        classes (int)            : number of multi-otsu sections in the image
        edge_pixels (int)        : pixels to discard along each side of the core
        core_end_pixels (int)    : pixels to discard at the coretop and bottom
            Both follow the core rather than the image, so they mean the same thing whether the
            section lies horizontally or upright; see the orientation module.
        dilate_kernel (int)      : side length of the square dilation kernel
        dilate_iter (int)        : number of dilation iterations
        erode_kernel (int)       : side length of the square erosion kernel
        erode_iter (int)         : number of erosion iterations
        produce_vis (bool)       : also return the intermediate images for visualisation

    Todo:
        make work for arbitrary number of classes
    """
    L_star = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:,:,0]
    thresholded_colour = threshold_image(L_star, classes=classes)
    eroded_colour = erode_image(thresholded_colour, kernel=np.ones((erode_kernel, erode_kernel), np.uint8), iterations=erode_iter)
    dilated_colour = dilate_image(eroded_colour, kernel=np.ones((dilate_kernel, dilate_kernel), np.uint8), iterations=dilate_iter)

    contours, _ = cv2.findContours(dilated_colour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)

    # Simplify the contour into a very simple polygon
    mask = np.zeros_like(img, dtype=np.uint8)
    cv2.drawContours(mask, [largest_contour], -1, (255, 255, 255), thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(largest_contour)
    cv2.rectangle(mask, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # edge_pixels trims the sides of the core and core_end_pixels its ends, so which image axis
    # each one applies to depends on which way round the detected core lies
    if orientation.long_axis_of(h, w) == orientation.ROWS:
        row_trim, column_trim = core_end_pixels, edge_pixels
    else:
        row_trim, column_trim = edge_pixels, core_end_pixels

    cropped_image = img[y+row_trim:y+h-row_trim, x+column_trim:x+w-column_trim]

    # trimming more than the core measures leaves nothing, which would otherwise fail much later
    # with an unhelpful assertion from imwrite
    if cropped_image.size == 0:
        raise ValueError(
            f"cropping left nothing: the detected core is {w}x{h} px but edge_pixels={edge_pixels} "
            f"and core_end_pixels={core_end_pixels} trim {2 * row_trim} px off its height and "
            f"{2 * column_trim} px off its width"
        )

    if produce_vis:
        return thresholded_colour, eroded_colour, dilated_colour, mask, cropped_image

    return cropped_image

def threshold_image(channel: cv2.typing.MatLike, classes: int) -> cv2.typing.MatLike:
    """uses the multi-otsu method to get the core-like colour threshold from the image histogram
    Params:
        channel (cv2.typing.MatLike) : single colour channel from image which is used to threshold
        classes (int)                : number of multi-otsu colour sections in the image

    Todo:
        make work with arbitrary number of classes
    """
    thresholds = threshold_multiotsu(channel, classes=classes)
    return cv2.inRange(channel, int(thresholds[0]), int(thresholds[1]))

def erode_image(img: cv2.typing.MatLike,
                kernel: np.ndarray = np.ones((5, 5), np.uint8),
                iterations: int = 3) -> cv2.typing.MatLike:
    """erodes the large sections of core-like colours to contiguous polygons
    Params:
        img (cv2.typing.MatLike) : image to erode
        kernel (np.ndarray) : kernel whose size affects erosion
        iterations (int) : number of erosion iterations

    Todo:
        Work out how changing the kernel changes the effect
    """
    return cv2.erode(img, kernel, iterations=iterations)

def dilate_image(img: cv2.typing.MatLike,
                 kernel: np.ndarray = np.ones((5, 5), np.uint8),
                 iterations: int = 10) -> cv2.typing.MatLike:
    """dilates the eroded core-like sections back out, closing gaps between them
    Params:
        img (cv2.typing.MatLike) : image to dilate
        kernel (np.ndarray) : kernel whose size affects dilation
        iterations (int) : number of dilation iterations

    Todo:
        Work out how changing the kernel changes the effect
    """
    return cv2.dilate(img, kernel, iterations=iterations)

def test_params(kernel_range: int = 5, iterations_range: int = 10, path='./Dataset/Exp_339'):
    """tests the effect of different kernel sizes and iterations on the image
    Params:
        kernel_range (int) : range of kernel sizes to test
        iterations_range (int) : range of iterations to test
    """
    fails = np.zeros(shape=(kernel_range, iterations_range,kernel_range, iterations_range))
    UnCroppedDataset = file_utils.ImageReader(path)
    for img, newpath in tqdm.tqdm(UnCroppedDataset):
        for dilate_kernel in range(1,kernel_range):
            for dilate_iterations in range(1,iterations_range):
                for erode_kernel in range(1,kernel_range):
                    for erode_iterations in range(1,iterations_range):
                        test = auto_crop(img, dilate_kernel=dilate_kernel, dilate_iter=dilate_iterations, erode_kernel=erode_kernel, erode_iter=erode_iterations)
                        if 'CC' not in newpath and test.shape[1] < file_utils.read_image(path+'/'+newpath)[0].shape[1]*0.9:
                            print(newpath)
                            #plt.imshow(test)
                            #plt.show()

                            fails[dilate_kernel, dilate_iterations, erode_kernel, erode_iterations] += 1
                        elif np.sum(np.all(test[:,0,:] > 240,axis=1))>test.shape[0]*0.2:
                            print(test[:,0,:]>240)
                            print(img.shape)
                            white_pixels = np.argwhere(np.all(test > 240, axis=2))
                            print("White pixel locations:", white_pixels)
                            print(newpath)
                            #plt.imshow(test)
                            #plt.show()
                            fails[dilate_kernel, dilate_iterations, erode_kernel, erode_iterations] += 1
    return fails / len(UnCroppedDataset)  # normalise by number of images

def test_param(erode_kernel=5, erode_iter=3, dilate_kernel=5, dilate_iter=7, path='./coreclean/Dataset/Exp_339'):
    """tests the effect of different kernel sizes and iterations on the image
    Params:
        kernel_range (int) : range of kernel sizes to test
        iterations_range (int) : range of iterations to test
    """
    white = 0
    short = 0
    UnCroppedDataset = file_utils.ImageReader(path)
    # Skip the first 380 images
    for i, (img, newpath) in tqdm.tqdm(enumerate(UnCroppedDataset)):
        if i > 380:
            test = auto_crop(img, dilate_kernel=dilate_kernel, dilate_iter=dilate_iter, erode_kernel=erode_kernel, erode_iter=erode_iter)

            size_constraints = (test.shape[1] > (200*150*0.95) and test.shape[1] < (200*150*1.05))  or (test.shape[1] > (200*120*0.95) and test.shape[1] < (200*120*1.05))

            if np.sum(np.all(test[:,0,:] > 240,axis=1))>test.shape[0]*0.2:
                print(newpath)
                plt.imshow(test)
                plt.show()
                white += 1

            elif not ('CC' in newpath or 'H_7' in newpath) and not size_constraints:
                print(newpath)
                print(test.shape[1])
                plt.imshow(test)
                plt.show()
                short += 1


    return (white + short) / len(UnCroppedDataset), white, short  # normalise by number of images

if __name__ == "__main__":
    # test image
    print(test_param())
