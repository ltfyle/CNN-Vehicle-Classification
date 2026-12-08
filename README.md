# CNN Vehicle Classification

A six-stage image classification project comparing sequential, ResNet-style and Xception-style CNNs trained from scratch, transfer learning with a pretrained Xception-41 model, and two off-the-shelf tools (Teachable Machine and Claude Code), all on the same dataset of 5,600 vehicle images across 7 classes.

📄 **[Read the full report](https://www.overleaf.com/project/6b0f39e9e3d2d1efc3b26110/share#01b874ace6328069e63caa399deb12a40e5e5b38cdffeecf)**

## Results

| Approach | Model | Accuracy |
|---|---|---|
| Sequential CNN (from scratch) | 3 conv blocks + dropout + RandomContrast | 82.8% (test) |
| Xception-style CNN (from scratch) | Separable conv residual blocks | 90% (validation) |
| ResNet-style CNN (from scratch) | Conv residual blocks + BatchNorm | 92% (validation) |
| Transfer learning | Xception-41 (ImageNet), last block fine-tuned | **97.4% (test)** |
| Off-the-shelf tool | Teachable Machine | 97.9% (test) |
| Off-the-shelf tool | CNN built by Claude Code | **99.1% (test)** |

### Task 5 Validation and Test Results
![Task 5 val accuracies and log-losses](figures/loss_acc_task6.png)
### Comparing Task 5 best model and off the shelf tools- Per Class Recall 
![Confusion matrices for the final three models](figures/confusion_matrices_1.png)

## Key findings

- **Model size mattered most for the sequential CNN.** Finding the right number of layers and filters, plus modest regularization (dropout) and a single well-chosen augmentation, gave the best results. Stacking several augmentations or regularization techniques caused underfitting.
- **More complex architectures beat the sequential model by a wide margin.** Both residual architectures outperformed it, and the Xception-style models trained much faster thanks to depthwise separable convolutions.
- **Transfer learning outperformed every from-scratch approach.**
- **Off-the-shelf tools did slightly better than transfer learning.** The Claude Code model's main improvement was a larger input size (299×299 vs. 128×128).
- **Auto-rickshaws were the hardest class** for all three final models, most often confused with cars and motorcycles.

## Project structure

| Notebook | Description |
|---|---|
| [Task 1](Task_1_notebook.ipynb) | Find the smallest CNN that can memorize the full dataset |
| [Task 2](Task_2_notebook.ipynb) | Train on a train/validation split and improve generalization |
| [Task 3](Task_3_notebook.ipynb) | Explore data augmentation |
| [Task 4](Task_4_notebook.ipynb) | Explore regularization (dropout, BatchNorm, L2) |
| [**Task 5**](Task_5_notebook.ipynb) | **ResNet- and Xception-style architectures, and transfer learning (best model)** |
| [**Task 6**](Task_6_notebook.ipynb) | **Comparison with Teachable Machine and Claude Code** |
| [Task 6: Claude Code model](Task_6_Claude_notebook.ipynb) | The CNN built by Claude Code, informed by Tasks 1–5 |

Training logs in the notebooks have been shortened for readability; the charts and final results are unchanged.

## Dataset

5,600 images in 7 classes (Auto Rickshaws, Bikes, Cars, Motorcycles, Planes, Ships, Trains), split 70/15/15 into training, validation and test sets. The [dataset](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification) is not included in this repository.

## Running the notebooks

The notebooks were written for Google Colab with a GPU runtime (**Runtime → Change runtime type → GPU**). They load the dataset from Google Drive, so to run them you will need to download the dataset and update the data path in the 'Mount Drive' sections of the notebooks.

Built with Keras (tensorflow backend) and KerasHub.
