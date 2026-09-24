import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.io as TIO
import tqdm
from torch.utils.data import DataLoader, Dataset

from . import file_utils
from . import segmentation

def is_cuda():
    """
    Check if CUDA is available and return a boolean value.
    """
    return torch.cuda.is_available()

## Turning Dataset into pytorch
class CustomImageDataset(Dataset):
    def __init__(self, image_dir, transform=None, color_transform=None):
        """
        Args:
            image_dir (str): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on an image.
            color_transform (callable, optional): Optional transform to be applied on the RGB channels only.
        """
        self.image_dir = image_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform
        self.color_transform = color_transform
        # Sort image files alphabetically so the order is deterministic
        self.image_files.sort()

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = TIO.read_image(img_path, mode=TIO.ImageReadMode.RGBA).float() / 255.0
        img_rgb = image[:3, :, :]  # Extract RGB channels
        mask = image[3, :, :]  # Extract alpha channel as segmentation mask

        if self.transform:
            combined = torch.cat((img_rgb, mask.unsqueeze(0)), dim=0)
            transformed = self.transform(combined)
            img_rgb = transformed[:3, :, :]
            mask = transformed[3, :, :]

        if self.color_transform:
            img_rgb = self.color_transform(img_rgb)

        # Convert mask to binary (0 or 1)
        mask = (mask > 0).float()
        return img_rgb, mask

class RandomFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img = torch.flip(img, [1])
        return img


class RandomLABColorTransform:
    def __init__(self, lightness_shift=2.38, a_shift=0.76, b_shift=1.37, noise_fraction=0.1):
        """
        Random color augmentation in the LAB color space.

        Args:
            lightness_shift (float): The maximum range to randomly shift the lightness (L channel).
            a_shift (float): The maximum range to randomly shift the A channel.
            b_shift (float): The maximum range to randomly shift the B channel.
            noise_fraction (float): Fraction of the above shifts that is actually applied.
        """
        self.lightness_shift = lightness_shift * noise_fraction
        self.a_shift = a_shift * noise_fraction
        self.b_shift = b_shift * noise_fraction

    def __call__(self, img_rgb):
        """
        Args:
            img_rgb (torch.Tensor): Image tensor in RGB format (C, H, W).

        Returns:
            torch.Tensor: Augmented image tensor in RGB format (C, H, W).
        """
        # Convert the image from Tensor (C, H, W) to numpy array (H, W, C)
        img_rgb = img_rgb.permute(1, 2, 0).cpu().numpy()

        # Convert RGB to LAB color space. The shifts below are in real L*a*b* units, which OpenCV's
        # 8-bit LAB stores as L = L* * 255/100 and a = a* + 128, b = b* + 128.
        img_lab = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

        # Apply random lightness shift
        if random.random() > 0.5:  # Randomly decide whether to shift lightness
            shift_L = random.gauss(0, self.lightness_shift)
            img_lab[..., 0] = np.clip(img_lab[..., 0] + shift_L * 255/100, 0, 255)

        # Apply random chroma shift (A and B channels)
        if random.random() > 0.5:
            shift_A = random.gauss(0, self.a_shift)
            img_lab[..., 1] = np.clip(img_lab[..., 1] + shift_A, 0, 255)

        if random.random() > 0.5:
            # Apply random B channel shift
            shift_B = random.gauss(0, self.b_shift)
            img_lab[..., 2] = np.clip(img_lab[..., 2] + shift_B, 0, 255)

        # Convert back to RGB
        img_rgb_augmented = cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

        # Convert back to tensor (C, H, W)
        img_rgb_augmented = torch.tensor(img_rgb_augmented).float() / 255.0
        img_rgb_augmented = img_rgb_augmented.permute(2, 0, 1)  # Convert to (C, H, W)

        return img_rgb_augmented

class SwitchClusterTransform:
    def __init__(self, cluster1=(47.8/100 * 255, -0.75+128, 5.07+128), cluster2=(46.92/100 * 255, 0.65+128, 6.97+128), cluster_size=1):
        """
        Colour augmentation that shifts an image between two colour clusters in LAB space.

        Args:
            cluster1 (tuple): Mean (L, A, B) of the first cluster in 8-bit OpenCV LAB units.
            cluster2 (tuple): Mean (L, A, B) of the second cluster in 8-bit OpenCV LAB units.
            cluster_size (float): Distance from a cluster mean within which an image counts as part of that cluster.
        """
        self.cluster1 = cluster1
        self.cluster2 = cluster2
        self.cluster_size = cluster_size

    def __call__(self, img_rgb):
        """
        Args:
            img_rgb (torch.Tensor): Image tensor in RGB format (C, H, W).

        Returns:
            torch.Tensor: Augmented image tensor in RGB format (C, H, W).
        """
        # Convert the image from Tensor (C, H, W) to numpy array (H, W, C)
        img_rgb = img_rgb.permute(1, 2, 0).cpu().numpy()

        # Convert RGB to LAB color space
        img_lab = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        if random.random() > 0.5:
            # Decide which cluster this patch belongs to, from its mean colour
            mean_lab = np.mean(img_lab, axis=(0, 1))
            dist_to_cluster1 = np.linalg.norm(mean_lab - np.array(self.cluster1))
            dist_to_cluster2 = np.linalg.norm(mean_lab - np.array(self.cluster2))

            # Patches sitting near neither cluster are left alone
            if min(dist_to_cluster1, dist_to_cluster2) < self.cluster_size:
                if dist_to_cluster1 < dist_to_cluster2:
                    nearest_cluster, other_cluster = self.cluster1, self.cluster2
                else:
                    nearest_cluster, other_cluster = self.cluster2, self.cluster1

                # Keep each colour's offset from its own cluster mean, but re-centre it on the other
                img_lab = img_lab + (np.array(other_cluster) - np.array(nearest_cluster))

        # Convert back to RGB, clipping so the cast to uint8 cannot wrap around
        img_rgb_augmented = cv2.cvtColor(np.clip(img_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

        # Convert back to tensor (C, H, W)
        img_rgb_augmented = torch.tensor(img_rgb_augmented).float() / 255.0
        img_rgb_augmented = img_rgb_augmented.permute(2, 0, 1)  # Convert to (C, H, W)

        return img_rgb_augmented

class ToDevice(torch.nn.Module):
    """
    A custom PyTorch module to move tensors to a specified device.
    """
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x):
        return x.to(self.device)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.device})"

def IoUmetric(pred, gt):
    """
    Mean per-patch IoU of the disturbance class.

    The labels use class 1 for undisturbed sediment, so both tensors are inverted to put
    disturbance - the minority class, and the one worth measuring - in the foreground.

    Args:
        pred (torch.Tensor): Model logits, (N, 2, H, W).
        gt (torch.Tensor): Ground truth masks, (N, H, W), 1 for undisturbed sediment.

    Returns:
        torch.Tensor: Scalar mean IoU. A patch with no disturbance in either the label or
        the prediction scores 1.0, since the model correctly found nothing.
    """
    pred = torch.argmax(pred, dim=1)
    gt = 1-gt
    pred = 1-pred

    intersection = gt * pred
    union = gt + pred - intersection

    # Smoothing both terms keeps 0/0 at 1.0 instead of 0.0, and keeps IoUloss finite
    iou = (intersection.sum(dim=(1, 2)) + 1e-6) / (union.sum(dim=(1, 2)) + 1e-6)

    return iou.mean()

class IoUloss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        return -(IoUmetric(pred, gt).log())

def replace_alpha_channel(image, alpha_channel):
    """
    Replace the alpha channel of an image with a new alpha channel.

    Args:
        image (torch.Tensor): The original image tensor.
        alpha_channel (torch.Tensor): The new alpha channel tensor.

    Returns:
        torch.Tensor: The image with the replaced alpha channel.
    """
    # Ensure the alpha channel is in the correct shape
    if len(alpha_channel.shape) == 2:
        alpha_channel = alpha_channel.unsqueeze(0)
    # Concatenate the RGB channels with the new alpha channel
    return torch.cat((image[:3, :, :], alpha_channel), dim=0)

def calc_iou(model, loader):
    """
    Calculate the Intersection over Union (IoU) for a given model and data loader.

    Args:
        model (torch.nn.Module): The segmentation model.
        loader (torch.utils.data.DataLoader): The data loader for the dataset.

    Returns:
        float: The average IoU across all batches.
    """
    accuracy_list = []
    iou_list = []
    model.eval()
    with torch.no_grad():
        for batch, targets in tqdm.tqdm(loader):
            batch = batch.to(next(model.parameters()).device)
            targets = targets.to(next(model.parameters()).device)
            outputs = model(batch)
            iou = IoUmetric(outputs, targets)
            accuracy_list.append((outputs.argmax(dim=1) == targets).float().mean())
            iou_list.append(iou.item())
    iou_sd = np.std(iou_list)
    return sum(iou_list) / len(iou_list), sum(accuracy_list) / len(accuracy_list), iou_sd

def determine_color_transform(path):
    """
    Determine color transform plane based on the directory of images
    """
    reader = file_utils.ImageReader(path)
    mean_colors = []
    for img, imgpath in tqdm.tqdm(reader):
        try:
            LAB = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            L, A, B = cv2.split(LAB)
            mean_L = np.mean(L)
            mean_A = np.mean(A)
            mean_B = np.mean(B)
            mean_colors.append([mean_L, mean_A, mean_B])
        except Exception as e:
            print(f"Error converting image {imgpath} to LAB: {e}")
            plt.imshow(img)
            plt.show()


    mean_colors = np.array(mean_colors)
    mean_colors = pd.DataFrame(mean_colors, columns=['L', 'A', 'B'])
    mean_colors.to_csv('./colour_map', index=False)

if __name__ == "__main__":
    # Example usage of calc_iou
    image_dir = "./coreclean/Dataset/bigpatch"  # Replace with your image directory
    batch_size = 100

    # Define transformations
    transform = None
    color_transform = None

    # Create dataset and dataloader
    dataset = CustomImageDataset(image_dir)
    test, train = torch.utils.data.random_split(dataset, [int(len(dataset)*0.2), len(dataset) - int(len(dataset)*0.2)])
    dataloader = DataLoader(test, batch_size=batch_size, shuffle=False)

    # Load your model (replace with your model loading code)
    model = segmentation.SegNet(kernel_size=5)  # Replace with your model
    model.load_state_dict(torch.load('./coreclean/Dataset/models/7/segnetRF2.pth'))  # Load your model weights

    # Calculate IoU
    iou, accuracy, sd = calc_iou(model, dataloader)
    print(f"Mean IoU: {iou:.4f}, Mean Accuracy: {accuracy:.4f}, IoU SD: {sd:.4f}")
