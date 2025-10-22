# CNN ARCHITECTURE COMPARISON: BASELINE, RESNET, & DEPTHWISE (CIFAR-10)


# **I. PROJECT OVERVIEW:**
This project is an empirical study designed to evaluate the performance characteristics of three prevalent Convolutional Neural Network (CNN) architectures on the CIFAR-10 image classification dataset (10 classes). The primary objective is to conduct a comparative analysis of these architectures based on their Classification Accuracy, Computational Efficiency, and Convergence Rate.

1) **Baseline CNN:** A simple, shallow CNN architecture.
2) **ResNet-like Model (Residual Network):** A deep architecture utilizing **Residual Connections** (skip connections) to improve learning capability and mitigate the **Vanishing Gradient** problem.
3) **Depthwise Separable CNN (MobileNet-style):** A parameter-efficient architecture that employs **Depthwise Separable Convolution** to drastically reduce the number of parameters and computational cost.

**Key Findings:** The **ResNet Model** achieved the highest classification accuracy (88.62%), demonstrating the superior effectiveness of the Residual architecture for deep learning tasks.

# **II. FINAL TRAINING RESULTS (CIFAR-10 Test Set):**
The models were trained for a maximum of 50 epochs with a Batch Size of 256 and Early Stopping patience of 10. The best performance was achieved by the ResNet architecture.

| Model Architecture | Final Accuracy (Acc) | F1-Score | Stop Epoch | Time/Epoch (Avg) |
| :---: | :---: | :---: | :---: | :---: |
| **ResNet-like Model** | **0.8862** | **0.8862** | **34** | ~30.0s |
| Baseline CNN | 0.7716 | 0.7706 | 49 | ~25.4s |
| Depthwise Separable CNN | 0.6590 | 0.6571 | 50 | ~25.2s |

# **III. DATA AND PREPROCESSING:**
The project utilizes the **CIFAR-10** dataset, consisting of 60,000 $32 \times 32$ color images across 10 classes.

### Data Augmentation and Normalization

To prevent overfitting and ensure numerical stability, the following standard techniques were applied:

* **Data Augmentation:** Random Horizontal Flip, Random Rotation (10 degrees), and Color Jitter (brightness 0.2).
* **Normalization:** Applied using the standard CIFAR-10 channel means and standard deviations to properly center the data:
    * **Mean:** (0.4914, 0.4822, 0.4465)
    * **Std Dev:** (0.2023, 0.1994, 0.2010)

### Training Configuration

* **Optimizer:** AdamW
* **Learning Rate Scheduler:** StepLR
* **Loss Function:** Cross-Entropy Loss
* **Regularization:** Gradient Clipping and Early Stopping (patience=10) were implemented for robust training.

# **IV. IN-DEPTH PERFORMANCE ANALYSIS:**
### ResNet Dominance

The **ResNet-like Model** achieved a 11.46% higher accuracy than the Baseline CNN and converged much faster (stopping at Epoch 34). This confirms the critical role of **Residual Connections** in enabling efficient training of deeper networks on complex image data.

### Depthwise CNN Underperformance

The **Depthwise Separable CNN** performed significantly worse than the Baseline model (65.90% vs 77.16%). This result suggests that despite its parameter efficiency, the DW architecture, as implemented in this relatively shallow configuration, suffers from an **information bottleneck** and lacks the necessary expressive power to capture the feature complexity of CIFAR-10 compared to standard convolutions.

### Baseline Stability

The Baseline CNN showed stable performance (77.16%) but required nearly the full 50 epochs to stop, indicating a slower convergence rate compared to ResNet.

# **V. INSTALLATION AND RUN INSTRUCTIONS
### 1. Project Structure:

The project is organized into the following file structure for clarity and modularity:
├── data/                  # Local directory for CIFAR-10 dataset

├── venv/                  # Python Virtual Environment (ignored by Git)

├── models.py              # Defines all CNN architectures (Baseline, ResNet, Depthwise)

├── data_utils.py          # Handles Data Augmentation, Normalization, and DataLoader setup

├── train_utils.py         # Contains utility classes (EarlyStopping, Metrics calculation)

├── main.py                # Main script for training loop and model comparison

├── README.md              # Project documentation (this file)

└── .gitignore             # Files to exclude from Git (e.g., checkpoints, data)

### 2. Requirements:
Ensure you have Python 3.8+ installed. The following libraries are required:

```bash
pip install torch torchvision numpy scikit-learn matplotlib
```
# 3. Running the Projects:
1.  **Clone the Repository:**
    ```bash
    git clone [Your-GitHub-Repo-Link-Here]
    cd [Your-Project-Folder-Name]
    ```

2.  **Run the Main Script:**
    Execute the main script. This will automatically download the CIFAR-10 dataset, initialize, train, and compare the three models, printing the final summary to the console.

    ```bash
    python main.py
    ```
    *(Note: Training will automatically utilize a CUDA-enabled GPU if available, or fall back to CPU.)*

