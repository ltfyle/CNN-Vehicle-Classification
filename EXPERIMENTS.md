# Experiment Data

Full results for every model trained in this project, collected from the experiment logs for each task. Unless noted, metrics are on the **validation set**. Best result in each section is in **bold**. See the [final report](CNN_Classification_Project___Final_Report.pdf) for discussion.

**Contents:** [Task 1](#task-1-memorization-full-dataset) · [Task 2](#task-2-generalization) · [Task 3](#task-3-data-augmentation) · [Task 4](#task-4-regularization) · [Task 5](#task-5-alternative-architectures-and-transfer-learning) · [Task 6](#task-6-off-the-shelf-tools-test-set)

## Task 1: Memorization (full dataset)

Goal: find the smallest CNN that can still memorize all 5,590 images. Trained and evaluated on the full dataset (no split). Descriptions such as "2.0, filter numbers/2" mean "model 2.0 with half the filters."

| Model | Description | Trainable params | Log-loss | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 1 | Starting | 104,191 | 0.038 | 0.986 | 0.986 | 0.986 | 0.986 |
| 1.1 | Removed block 5 | 137,847 | 0.004 | 0.999 | 0.999 | 0.999 | 0.999 |
| 2 | 1.0, removed last maxpool | 110,335 | 1.073 | 0.858 | 0.896 | 0.858 | 0.861 |
| 2.1 | 2.0, filter numbers/2 | 30,947 | 0.014 | 0.995 | 0.995 | 0.995 | 0.995 |
| 2.2 | 2.0, filter numbers/4 | 9,613 | 0.062 | 0.978 | 0.979 | 0.978 | 0.978 |
| 2.3 | 2.2, hidden layer: 32 units | 8,333 | 0.036 | 0.992 | 0.992 | 0.992 | 0.992 |
| 2.4 | 2.3, first block: 16 filters | 5,581 | 0.076 | 0.976 | 0.976 | 0.976 | 0.976 |
| 2.5 | 2.4, 8 units in block 2 | 4,941 | 0.173 | 0.936 | 0.939 | 0.936 | 0.935 |


**Selected:** model 2.3 (8,333 parameters, 99.2% accuracy).

## Task 2: Generalization

Trained on the training split and evaluated on the validation set.

| Model | Change | Log-loss | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 | baseline | 0.858 | 0.722 | 0.723 | 0.722 | 0.718 |
| 1.1 | flat-> gap | 1.039 | 0.636 | 0.658 | 0.636 | 0.641 |
| 1.2 | more filters lower | 0.611 | 0.795 | 0.803 | 0.797 | 0.798 |
| 1.3 | dropout | 0.651 | 0.780 | 0.786 | 0.780 | 0.780 |
| 1.4 | batchnorm | 0.657 | 0.787 | 0.796 | 0.787 | 0.786 |
| **1.5** | **4 blocks** | **0.523** | **0.830** | **0.832** | **0.830** | **0.831** |
| 1.6 | 3 blocks | 0.511 | 0.829 | 0.830 | 0.829 | 0.829 |
| 1.7 | 2 blocks | 0.829 | 0.718 | 0.719 | 0.719 | 0.714 |


**Selected:** model 1.6 (three blocks), effectively tied with the four-block model 1.5 but smaller.

## Task 3: Data Augmentation

Each augmentation added individually to the Task 2 baseline.

### Individual augmentations

| Augmentation | Factor | Log-loss | Accuracy | Precision | Recall | F1 | Epochs |
|---|---|---|---|---|---|---|---|
| None/Baseline | — | 0.561 | 0.803 | 0.805 | 0.803 | 0.803 | 200 |
| RandomFlip | Horizontal (run 1) | 1.958 | 0.242 | 0.179 | 0.242 | 0.171 | 80 |
| RandomFlip | Horizontal (run 2) | 0.598 | 0.803 | 0.809 | 0.803 | 0.803 | 175 |
| RandomSharpness | 0.1 | 1.104 | 0.634 | 0.669 | 0.634 | 0.619 | 100 |
| RandomRotation | 0.1 | 1.031 | 0.655 | 0.686 | 0.655 | 0.641 | 100 |
| RandomRotation | 0.2 | 1.113 | 0.628 | 0.651 | 0.628 | 0.615 | 100 |
| RandomZoom | 0.1 | 0.638 | 0.790 | 0.793 | 0.790 | 0.786 | 175 |
| RandomZoom | 0.2 | 0.605 | 0.796 | 0.802 | 0.796 | 0.794 | 250 |
| RandomZoom | 0.3 | 0.521 | 0.822 | 0.823 | 0.822 | 0.820 | 250 |
| RandomZoom | 0.4 | 0.599 | 0.807 | 0.808 | 0.807 | 0.805 | 200 |
| RandomBrightness | 0.1 | 0.497 | 0.828 | 0.831 | 0.828 | 0.827 | 250 |
| RandomBrightness | 0.2 | 0.660 | 0.776 | 0.784 | 0.776 | 0.775 | 120 |
| **RandomContrast** | **0.1** | **0.570** | **0.839** | **0.844** | **0.839** | **0.839** | **300** |
| RandomContrast | 0.2 | 0.642 | 0.774 | 0.788 | 0.774 | 0.773 | — |
| RandomErase | 0.1 | 0.509 | 0.833 | 0.842 | 0.833 | 0.833 | 300 |
| RandomErase | 0.2 | 0.513 | 0.838 | 0.843 | 0.838 | 0.837 | 300 |


### Combinations

RZ = RandomZoom 0.3, RB = RandomBrightness 0.1, RC = RandomContrast 0.1, RE = RandomErase 0.1.

| Augmentations | Log-loss | Accuracy | Precision | Recall | F1 | Epochs |
|---|---|---|---|---|---|---|
| RZ,RB,RC,RE | 0.534 | 0.811 | 0.815 | 0.811 | 0.807 | 200 |
| **RB,RC,RE** | **0.579** | **0.812** | **0.814** | **0.812** | **0.812** | **175** |
| RZ, RC, RE | 0.674 | 0.776 | 0.775 | 0.776 | 0.771 | 175 |
| RZ, RB, RE | 0.908 | 0.674 | 0.675 | 0.674 | 0.663 | 100 |
| RZ, RB, RC | 0.654 | 0.776 | 0.778 | 0.776 | 0.769 | 200 |
| RC,RE | 0.645 | 0.794 | 0.794 | 0.794 | 0.791 | 175 |


### Test set

| Model | Log-loss | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline | 0.522 | 0.808 | 0.808 | 0.808 | 0.806 |
| **RandomContrast 0.1** | **0.568** | **0.829** | **0.834** | **0.829** | **0.829** |


**Selected:** RandomContrast 0.1.

## Task 4: Regularization

All models use RandomContrast 0.1. "Setting" is the dropout rate or BatchNormalization momentum.

| Technique | Setting | With dropout | Log-loss | Accuracy | Precision | Recall | F1 | Epochs | Patience |
|---|---|---|---|---|---|---|---|---|---|
| Dropout | 0.5 | — | 0.582 | 0.794 | 0.802 | 0.794 | 0.794 | 140 | 30 |
| **Dropout** | **0.4** | — | **0.542** | **0.827** | **0.829** | **0.827** | **0.827** | **200** | **30** |
| Dropout | 0.3 | — | 0.592 | 0.810 | 0.821 | 0.810 | 0.810 | 150 | 30 |
| Dropout | 0.2 | — | 0.571 | 0.822 | 0.830 | 0.821 | 0.821 | 150 | 30 |
| BatchNorm | momentum=0.99 | Yes (0.4) | 0.884 | 0.760 | 0.792 | 0.760 | 0.752 | 80 | 30 |
| BatchNorm | momentum=0.99 | Yes (0.4) | 0.897 | 0.786 | 0.808 | 0.786 | 0.782 | 120 | 50 |
| BatchNorm | momentum=0.9 | Yes (0.4) | 0.623 | 0.812 | 0.823 | 0.812 | 0.811 | 140 | 50 |
| L2 Regularization | — | Yes (0.4) | 0.587 | 0.801 | 0.813 | 0.801 | 0.800 | 250 | 30 |
| L2 Regularization | — | No | 0.587 | 0.797 | 0.803 | 0.797 | 0.796 | 300 | 30 |


**Selected:** dropout 0.4 with RandomContrast 0.1 (the baseline).

## Task 5: Alternative Architectures and Transfer Learning

ResNet-style and Xception-style models were trained from scratch; `xcptn_*` models use a pretrained Xception-41 (ImageNet). Times are total training time, with time per epoch computed from it.

| Model | Description | Eval set | Log-loss | Accuracy | Precision | Recall | F1 | Epochs | Trainable params | Time (s) | s / epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Task 4 baseline (sequential) | Validation | 0.542 | 0.827 | 0.829 | 0.827 | 0.827 | 200 | — | — | — |
| resnet_1 | 32->128 filters, maxpooling 2 | Validation | 0.633 | 0.894 | 0.897 | 0.894 | 0.895 | 119 | 298,471 | 368.1 | 3.09 |
| resnet_2 | added batch normalization | Validation | 0.351 | 0.929 | 0.929 | 0.929 | 0.929 | 168 | 299,815 | 865.0 | 5.15 |
| resnet_3 | added dropout 0.2 | Validation | 0.466 | 0.866 | 0.870 | 0.866 | 0.866 | 115 | 299,815 | 605.9 | 5.27 |
| resnet_4 | 32+32->128 fltrs, rmvd drpt | Validation | 0.403 | 0.924 | 0.926 | 0.924 | 0.924 | 129 | 319,559 | 719.4 | 5.58 |
| resnet_5 | 5x16 + 32 + 64 filters | Validation | 1.794 | 0.822 | 0.829 | 0.822 | 0.822 | 156 | 95,959 | 973.8 | 6.24 |
| resnet_6 | 5x16 + 32 -> 128 filters | Validation | 1.900 | 0.827 | 0.829 | 0.827 | 0.826 | 187 | 326,935 | 1301.7 | 6.96 |
| resnet_7 | resnet_2 w L2 | Validation | 0.494 | 0.904 | 0.912 | 0.904 | 0.905 | 128 | 299,815 | 195.6 | 1.53 |
| xception_1 | 32->128 filters,no dense | Validation | 0.967 | 0.863 | 0.868 | 0.863 | 0.863 | 149 | 51,911 | 192.4 | 1.29 |
| xception_2 | added dropout 0.5 | Validation | 0.953 | 0.876 | 0.879 | 0.876 | 0.876 | 159 | 51,911 | 216.8 | 1.36 |
| xception_3 | 32->512 filters | Validation | 1.450 | 0.901 | 0.902 | 0.901 | 0.901 | 207 | 724,935 | 323.8 | 1.56 |
| xception_4 | xception_3 w L2 | Validation | 1.176 | 0.899 | 0.902 | 0.899 | 0.899 | 153 | 724,935 | 237.0 | 1.55 |
| xcptn_1 | no dense | Validation | 0.113 | 0.958 | 0.958 | 0.958 | 0.958 | 8 | 14,343 | 5.1 | 0.64 |
| xcptn_2 | dense 32 | Validation | 0.145 | 0.944 | 0.945 | 0.944 | 0.944 | 7 | 65,799 | 6.9 | 0.98 |
| xcptn_3 | dense 64 | Validation | 0.154 | 0.947 | 0.948 | 0.947 | 0.947 | 8 | 131,591 | 6.0 | 0.75 |
| xcptn_4 | dense 128 | Validation | 0.161 | 0.953 | 0.955 | 0.953 | 0.953 | 8 | 263,175 | 6.5 | 0.81 |
| xcptn_5 | xcptn_1 + drpt 0.25 | Validation | 0.116 | 0.961 | 0.961 | 0.961 | 0.961 | 9 | 14,343 | 6.8 | 0.75 |
| xcptn_6 | xcptn_4 + drpt 0.25 | Validation | 0.151 | 0.952 | 0.953 | 0.952 | 0.952 | 9 | 263,175 | 6.0 | 0.67 |
| xcptn_7 | xcptn_5, RC 0.1 | Validation | 0.150 | 0.964 | 0.965 | 0.964 | 0.964 | 68 | 14,343 | 100.0 | 1.47 |
| xcptn_8 | xcptn_5, RB 0.1 | Validation | 0.122 | 0.966 | 0.966 | 0.966 | 0.966 | 58 | 14,343 | 82.3 | 1.42 |
| xcptn_9 | xcptn_8,finetuning block 14 | Validation | 0.095 | 0.964 | 0.965 | 0.964 | 0.964 | 251 | 4,755,975 | 358.0 | 1.43 |
| xcptn_10 | xcptn_9, 1e-5->1e-6 | Validation | 0.106 | 0.963 | 0.964 | 0.963 | 0.963 | 198 | 4,755,975 | 289.2 | 1.46 |
| xcptn_11 | xcptn_10, tune -3 | Validation | 0.110 | 0.960 | 0.960 | 0.960 | 0.959 | 300 | 3,173,895 | 418.9 | 1.40 |
| xcptn_9_test | no dense + drpt 0.25 + RB 0.1 + tune -6 | **Test** | 0.083 | 0.974 | 0.974 | 0.974 | 0.974 | 251 | 4,755,975 | 358.0 | 1.43 |


**Selected:** xcptn_9 (fine-tuned last block), evaluated on the test set: **97.4% accuracy, 0.083 log-loss**.

## Task 6: Off-the-Shelf Tools (test set)

| Model | Accuracy | Log-loss |
|---|---|---|
| xcptn_9 (Task 5 best) | 0.974 | 0.083 |
| **Claude Code** | **0.991** | **0.019** |
| Teachable Machine | 0.979 | 0.065 |


### Per-class recall

| Model | Auto-Rickshaws | Bikes | Cars | Motorcycles | Planes | Ships | Trains |
|---|---|---|---|---|---|---|---|
| xcptn_9 | 0.942 | 0.992 | 0.975 | 0.967 | 0.983 | 1.000 | 0.959 |
| Claude Code | 0.971 | 0.992 | 0.992 | 0.992 | 1.000 | 0.992 | 1.000 |
| Teachable Machine | 0.962 | 1.000 | 0.958 | 0.967 | 0.983 | 0.992 | 0.992 |


A first Teachable Machine evaluation scored 24.9% because the test images were scaled to [0, 1] instead of [−1, 1]; it is excluded above.
