"""chronology module cuts and joins core sections into spliced composite records.
"""
import cv2
import matplotlib.pyplot as plt
import pandas as pd

from . import file_utils
from . import orientation


def get_core_sections(tops='./chronology/tops.csv', bottoms='./chronology/bottoms.csv', path='./Dataset/Cropped/', composite_path='./Composite', leg=339):
    '''selects and crops cores from a list of the tops and bottoms of splice sections'''
    tops = pd.read_csv(tops)
    bottoms = pd.read_csv(bottoms)

    cores = []
    for i in range(len(tops)):
        top = tops.iloc[i]
        bottom = bottoms.iloc[i]
        print(bottom)
        needed_sections = range(top['Section'], bottom['Section'] + 1)
        print(f'we need, {needed_sections}')
        top_of_top = top['TopOffset (cm)']
        bottom_of_bottom = bottom['BottomOffset (cm)']
        print(f'we need, {top_of_top} to {bottom_of_bottom}')

        full_needed = []
        for section in needed_sections:
            full_needed.append(str(leg) + '_' + top['site'] + top['hole'] + '_' + f"{int(top['core']):02d}" + top['Type'] + '_' + str(section))
        print(full_needed)

        for index, core in enumerate(full_needed):
            if index == 0:
                cropped = get_core(core, top=top_of_top, path=path)
            elif index == len(full_needed) - 1:
                cropped = get_core(core, bottom=bottom_of_bottom, path=path)
            else:
                cropped = get_core(core, path=path)
            cores.append(cropped)
            file_utils.save_image(cropped, composite_path + '/' + str(i) + '-' + str(index) + '-' + core + '.tif')

    combine_cores(cores)


def get_core(core, top=None, bottom=None, path='./Dataset/Cropped/'):
    '''gets a core from the path and crops it to the top and bottom'''
    print(core)
    core = file_utils.read_image(path + core + '.tif')[0]

    print(core.shape)
    if orientation.is_vertical(core):
        # lay the section on its side so the splice runs along the image width
        core = cv2.rotate(core, cv2.ROTATE_90_CLOCKWISE)
        print(core.shape)

    if top is not None:
        top = int(200 * top)
        core = core[:, top:, :]
    if bottom is not None:
        bottom = int(200 * bottom)
        core = core[:, :bottom, :]

    return core

def combine_cores(cores, plot=True):
    '''crops a list of core images to a common height and joins them end to end

    The sections have already been laid on their side by get_core, so the common axis is the
    height and they are joined along the width. Pass plot=False to skip the display, which is
    what a server or a batch run wants.
    '''
    # Find the minimum height (shape[0]) among all cores
    min_height = min(core.shape[0] for core in cores)

    # Crop all cores to the minimum height, taking from the middle of larger sections
    cropped_cores = []
    for core in cores:
        if core.shape[0] > min_height:
            start = (core.shape[0] - min_height) // 2
            end = start + min_height
            cropped_cores.append(core[start:end, :, :])
        else:
            cropped_cores.append(core)

    # Concatenate cores along the width (shape[1])
    combined_core = cv2.hconcat(cropped_cores)

    if plot:
        plt.imshow(combined_core)
        plt.show()

    return combined_core

if __name__ == "__main__":
    get_core_sections()
