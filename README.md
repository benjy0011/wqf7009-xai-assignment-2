# WQF7009 Assignment 2 · XAI on Brain MRI

Brain MRI classification with VGG16, Layer-wise Relevance Propagation (LRP), and Grad-CAM.

## Reproduce the reported results

1. Clone this repository, open a terminal in its root directory, and install the dependencies with `python -m pip install -r requirements.txt`. Open `Assignment_2.ipynb` in a Jupyter-compatible Python kernel.
2. Run `Assignment_2.ipynb` from top to bottom with `LOCAL_ARCHIVE = None`. It uses the bundled [assigned MRI dataset](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet) under `xai-series/data/brain_mri/`. The original `training/` and `testing/` folders contain 2,870 and 394 images, respectively. The notebook applies the reported duplicate exclusions during loading. The source commit is `3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79`. The original archive checksum and counts are in `dataset_receipt.json`.
3. Leave `RETRAIN = False` to reuse the bundled epoch-8 checkpoint, `vgg16_classifier.pt`. The notebook checks Downloads and the PyTorch cache for the official base ImageNet weights (`vgg16-397923af.pth`) and downloads them if needed. The first run needs internet access for the base VGG16 weights when they are unavailable locally.
4. The notebook regenerates the duplicate audit, split manifest, evaluation metrics, test predictions, and paired PNG and NPZ outputs for the five cases. To repeat training, set `RETRAIN = True` for the 12-epoch run. The results were produced on CPU with Python 3.9 and PyTorch 2.8.0.

## Run a single explanation method

With the bundled MRI folders in place, open `05_lrp.ipynb` or `06_gradcam.ipynb`, or run `python 05_lrp.py` or `python 06_gradcam.py` from this folder. Both methods use the shared loader in `xai_common.py`, the bundled checkpoint, and the five case definitions in `cases.json`. The scripts save the generated figures and numerical maps under `outputs/lrp/` or `outputs/grad_cam/`.
