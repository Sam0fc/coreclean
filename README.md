# CoreClean
CoreClean is a Python-based tool designed for preprocessing and cleaning sediment core data with CNNs. 

## Features


## Installation
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/Sam0fc/coreclean.git
pip install -r requirements.txt
```
On a machine without a GPU, add `--extra-index-url https://download.pytorch.org/whl/cpu` to get the
smaller CPU build of torch. The inference pipeline runs on CPU either way.

### Dependencies
- matplotlib
- tqdm
- pandas
- numpy
- opencv-python (cv2)
- scikit-image
- tifffile
- torch
- torchvision
- natsort

## Usage
Put coreclean in a directory, and run this code. When prompted, put your model in model.pth and image in TO_PROCESS/ 
```python
import coreclean

print('coreclean')
coreclean.setup_directories()
print('enter image and model')
input()
print('removing background')
coreclean.remove_background()
print('making patches')
coreclean.make_patches()
print('processing patches')
coreclean.process_patches()
print('stitching patches')
coreclean.stitch_patches()
print('done')
```
Model and image for testing are available in the `testing/` directory, you'll have to move them to the right place. The model is stored with Git LFS, so install `git-lfs` before cloning to get the real weights.

## Web app
Upload a core and choose which steps to run:
```bash
pip install -r requirements.txt
python -m coreclean.web --model path/to/model.pth
```
Then open <http://127.0.0.1:8000>. Without `--model` (or `CORECLEAN_MODEL`) the CNN steps are
disabled and the rest still run, so the app is usable before a model is trained.

Every step is independently selectable and works from the best input available — segmentation runs
on the cropped core if cropping was selected and on the upload otherwise. Available steps:

| Step | Needs a model | Output |
| --- | --- | --- |
| Background removal | no | `01_cropped.png` |
| Segmentation | yes | `02_segmented.png`, disturbance transparent |
| Confidence map | yes | `03_confidence.png`, shares segmentation's forward pass |
| Colour record | no | `04_colour_record.png` and `.csv` |
| Threshold baseline | no | `05_threshold_baseline.png`, with IoU against the CNN |

A full core takes minutes on CPU (about 128 s for the 24000 px bundled test image), so uploads are
queued and the page polls for progress. `--jobs N` allows N concurrent runs; each gets its own
working directory. `kernel_size` must match the checkpoint.

## Documentation
Documentation is an active WIP; Most code has docstrings.

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
`conftest.py` puts the package's parent directory on `sys.path`, so the suite runs from inside the
repository, from its parent, or by absolute path.
Tests that pin previously fixed defects carry a `# regression:` comment saying what broke, so
please leave those assertions in place rather than relaxing them.

## Contributing
Contributions are welcome! Please fork the repository and submit a pull request.

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.

## Contact
For questions or feedback, please contact [sh2154@cam.ac.uk](mailto:sh2154@cam.ac.uk).