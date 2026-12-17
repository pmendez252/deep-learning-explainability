# Deep Learning Explainability

A small PyTorch learning project for understanding CNN predictions and implementing Grad-CAM from scratch on MNIST. The workflow covers dataset exploration, model training, and critical inspection of attribution maps.

This project prepares for future Master's thesis research on EEG spectrograms, electrode contributions, and multimodal prediction of epilepsy-related outcomes. EEG functionality is not implemented here.

## Repository structure

```text
notebooks/
  01_mnist_exploration.ipynb
  02_mnist_cnn.ipynb
  03_mnist_grad_cam.ipynb
src/
  models/
    simple_cnn.py         # Shared CNN architecture
  explainability/
    grad_cam.py           # Reusable Grad-CAM function
data/                     # Local MNIST data (ignored)
outputs/                  # Figures and other generated artifacts
  checkpoints/            # Trained weights (ignored)
README.md
requirements.txt
.gitignore
```

The notebooks import the shared CNN from `src/models/simple_cnn.py` and the reusable Grad-CAM function from `src/explainability/grad_cam.py`. Notebook 03 also retains the explicit calculation for learning and checks it against the shared function. Selected figures can be committed; datasets, virtual environments, and checkpoints are excluded from Git.

## Installation

From the repository root, create and activate a virtual environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook
```

In Jupyter or VS Code, select the `.venv` Python kernel. Run each notebook from top to bottom, in the order below. Use the `notebooks/` working directory for notebook 01, whose data path is `../data`; notebooks 02 and 03 support either the repository root or `notebooks/`. The initial MNIST download requires internet access. CUDA is used when available; CPU execution is supported.

## Workflow

### 1. Explore MNIST

[01_mnist_exploration.ipynb](notebooks/01_mnist_exploration.ipynb) loads the official training and test datasets, inspects image shapes and pixel values, displays digit examples, and plots the training class distribution.

### 2. Train and evaluate the CNN

[02_mnist_cnn.ipynb](notebooks/02_mnist_cnn.ipynb) splits the original training set into 50,000 training and 10,000 validation images, keeping the official 10,000-image test set separate for final evaluation. It uses a fixed seed, batches of 64, cross-entropy loss, and Adam for three epochs.

The CNN has two padded convolutions (16 and 32 channels), each followed by ReLU and max pooling. Spatial dimensions decrease from 28 to 14 to 7. A small fully connected classifier maps the flattened features to ten raw class scores. The convolutional layers remain accessible for explanation hooks.

The notebook plots learning curves, evaluates test performance, displays predictions, and saves `outputs/checkpoints/mnist_cnn.pth`. It also verifies that reloading the state dictionary reproduces the model outputs.

The saved run achieved **98.25% validation accuracy** after epoch 3 and **98.56% test accuracy**, with a test loss of **0.0457**. These describe the recorded run; results may vary across environments.

### 3. Implement and inspect Grad-CAM

[03_mnist_grad_cam.ipynb](notebooks/03_mnist_grad_cam.ipynb) requires the checkpoint from notebook 02. After cloning the repository, run notebook 02 to generate it locally.

Grad-CAM is implemented by hand using PyTorch hooks and autograd, without an external attribution library. The notebook first shows each calculation explicitly, then packages the same steps in `compute_grad_cam` for repeated use:

1. Capture `conv2` activations before ReLU and pooling (32 feature maps of size 14 x 14).
2. Backpropagate a selected raw class score to obtain activation gradients.
3. Average gradients spatially to weight the feature maps.
4. Sum the weighted maps, apply ReLU, resize to 28 x 28, and normalize for display.

The outputs include individual heatmaps, overlays, comparisons of predicted and true classes for correct and incorrect predictions, three examples per digit, and twelve examples of sevens. Computing explanations does not update model weights.

## Current findings and limitations

The CNN classifies MNIST well, but the Grad-CAM maps are not uniformly informative. Some show small hotspots, and some correctly classified examples produce entirely zero maps. A zero map does not mean the model found no evidence for that digit: spatial gradient averaging and the final ReLU can discard attribution information.

Heatmaps summarize positive support for a selected score. They do not trace the entire digit, establish causality, or explain every aspect of a prediction. Each map is normalized independently, so colors cannot compare absolute attribution strength between images or classes. Classification accuracy alone does not validate an explanation.

Next experiments will compare post-ReLU target features, HiResCAM, and occlusion sensitivity to investigate these limitations. These comparisons are not implemented yet.

## Roadmap

- [x] MNIST dataset exploration.
- [x] CNN training, validation, test evaluation, and checkpoint reload.
- [x] Grad-CAM implementation from scratch.
- [x] Heatmap visualization and initial qualitative review across multiple digits.
- [ ] Investigate sparse and zero maps with alternative target features and attribution methods.
- [ ] Cross-check explanations using occlusion sensitivity.
- [ ] Future adaptation to EEG spectrograms and multimodal prediction.
