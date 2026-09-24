import os

import cv2
import numpy as np
import torch
import tqdm

from . import file_utils
from . import seg_utils
from . import segmentation


def run_model(patches_path='./test_images', save_path='./PATCHRESULT/', model_path='./coreclean/Dataset/models/7/segnetRF10.pth', patch_size=128, kernel_size=5, batch_size=100, output_greyscale=False, greyscale_path=None, progress=None):
    """
    Run the segmentation model on a directory of patches and save the segmented patches.

    Args:
        patches_path (str): Path to the directory of patches.
        save_path (str): Directory for the cut-outs, or for the greyscale maps if output_greyscale.
        model_path (str): Path to the pre-trained segmentation model.
        patch_size (int): Size of the patches used for segmentation.
        kernel_size (int): Size of the model's convolutional kernels, which must match the checkpoint.
        batch_size (int): Number of patches to segment at once.
        output_greyscale (bool): Write class probabilities to save_path rather than a cut-out.
        greyscale_path (str): Also write the greyscale maps here, from the same forward pass, so
            asking for both a mask and a confidence map costs one pass over the core rather than two.
        progress (callable): Called as progress(patches_done, patches_total) after each batch.
    """
    in_order, full_dataset = setup_data_loader(patches_path=patches_path, batch_size=batch_size, evaluation=True)

    segmentation_model = setup_model(kernel_size=kernel_size, model_path=model_path)

    cutout_dir = None if output_greyscale else save_path
    grey_dir = save_path if output_greyscale else greyscale_path
    targets = [directory for directory in (cutout_dir, grey_dir) if directory]

    for index, i in tqdm.tqdm(enumerate(iter(in_order))):
        # The loader is unshuffled, so a batch maps onto this slice of the sorted file list
        batch_filenames = full_dataset.image_files[index * batch_size:(index + 1) * batch_size]

        # Skip only if every output of the batch exists, so a run interrupted part way through a
        # batch redoes the whole batch instead of leaving the rest of it unwritten for good
        done = all(os.path.exists(os.path.join(directory, f))
                   for directory in targets for f in batch_filenames)
        if not done:
            batch = i[0]
            with torch.no_grad():
                predictions = segmentation_model(batch)  # Get the predictions from the model

            if grey_dir:
                probabilities = torch.softmax(predictions, dim=1)  # Apply softmax to get probabilities
                greyscale_output = probabilities[:, 1, :, :]  # Assuming class 1 is the target class
                for ind, prob_map in enumerate(greyscale_output):
                    prob_map = prob_map.cpu().detach().numpy() * 255  # Scale probabilities to [0, 255]
                    prob_map = prob_map.astype(np.uint8)  # Convert to uint8 for visualization
                    prob_map = cv2.cvtColor(prob_map, cv2.COLOR_GRAY2RGBA)  # Convert to RGBA format

                    file_utils.save_image(prob_map, os.path.join(grey_dir, batch_filenames[ind]))  # Save the greyscale result

            if cutout_dir:
                labels = torch.argmax(predictions, dim=1)  # Get the predicted class labels
                for ind, (j, k) in enumerate(zip(batch, labels)):
                    cut_out = seg_utils.replace_alpha_channel(j, k).permute(1, 2, 0).cpu().detach().numpy()
                    cut_out = cut_out * 255  # Scale the pixel values to [0, 255]
                    cut_out = cut_out.astype(np.uint8)  # Convert to uint8 for visualization
                    cut_out = cv2.cvtColor(cut_out, cv2.COLOR_BGRA2RGBA)

                    file_utils.save_image(cut_out, os.path.join(cutout_dir, batch_filenames[ind]))  # Save the patched result

        if progress is not None:
            progress(min((index + 1) * batch_size, len(full_dataset)), len(full_dataset))


def setup_model(kernel_size=5, model_path='segmentation_model.pth'):
    """
    Setup the segmentation model by loading the pre-trained weights.

    Args:
        kernel_size (int): Size of the convolutional kernel.
        model_path (str): Path to the pre-trained segmentation model.

    Returns:
        torch.nn.Module: The model, in evaluation mode.
    """
    segmentation_model = segmentation.SegNet(kernel_size=kernel_size)
    #segmentation_model = segmentation.FCN8s(n_class=2)
    segmentation_model.load_state_dict(torch.load(model_path, map_location='cpu'))
    segmentation_model.eval()  # BatchNorm must use its running statistics, not per-batch ones
    return segmentation_model


def setup_data_loader(patches_path='./test_images', batch_size=100, test_train_split=0.5, evaluation=False):
    """
    Setup the data loader for the patches.

    Args:
        patches_path (str): Path to the patches.
        batch_size (int): Size of the batches.
    """
    full_dataset = seg_utils.CustomImageDataset(
        image_dir=patches_path,
        transform=None,
        color_transform=None
    )
    if evaluation:
        return torch.utils.data.DataLoader(full_dataset, batch_size=batch_size, shuffle=False), full_dataset
    else:
        # Split the dataset into training and testing sets
        train_size = int(len(full_dataset) * test_train_split)
        test_size = len(full_dataset) - train_size
        train_data, test_data = torch.utils.data.random_split(full_dataset, [train_size, test_size])
        train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
        test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader


if __name__ == '__main__':
    run_model(patches_path='./coreclean/Dataset/LASTSEC', model_path='./coreclean/Dataset/models/CS/segnetCS6.pth', patch_size=256, kernel_size=5, batch_size=50, output_greyscale=False)
