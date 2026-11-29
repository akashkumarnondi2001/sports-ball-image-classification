# 🏀 Sports Ball Multiclass Image Classification (CNN & Transfer Learning)

A modular **Computer Vision** and **Deep Learning** pipeline built in Python with **TensorFlow/Keras** to classify images across **16 distinct sports ball categories**. The pipeline features toggle-based model selection supporting a **Custom VGG-style Deep CNN** alongside pre-trained transfer learning backbones (**MobileNetV2**, **VGG16**, and **ResNet50**).

---

### 📊 Dataset & Data Augmentation
* **Dataset:** [Kaggle Sports Balls Multiclass Image Classification](https://kaggle.com) (`16` target classes).
* **Input Resolution:** Standardized RGB images resized to `224 × 224 × 3`.
* **Data Augmentation Pipeline (`ImageDataGenerator`):**
  * **Training Set:** Pixel normalization (`rescale=1./255`), random rotation (`40°`), width & height shifting (`0.1`), nearest-neighbor fill mode, and horizontal flipping to improve generalization.
  * **Validation/Test Set:** Pixel normalization (`rescale=1./255`) with deterministic seeding (`seed=123`).

---

### 🧠 Modular Model Architectures
The notebook includes configuration flags (`USE_CustomConvulation`, `USE_MobileNet`, `USE_VGG16`, `USE_RestNet`) to benchmark multiple architectures seamlessly:

1. **Custom Deep CNN (`USE_CustomConvulation=True`):**
   * 5 convolutional blocks (`64 -> 128 -> 256 -> 512 -> 512` filters with `3×3` kernels, ReLU activation, and `2×2` MaxPooling).
   * Classification head with `BatchNormalization()`, `Dropout(0.35)`, dense layers (`220` and `60` units), and a `16`-class `softmax` output layer.
2. **Transfer Learning Backbones (Frozen ImageNet Weights):**
   * **MobileNetV2**, **VGG16**, and **ResNet50** with global average pooling (`pooling='avg'`), `BatchNormalization()`, `Dropout(0.35)`, L1-regularized dense layers, and `16`-class `softmax` output.

---

### 🛠️ Tech Stack
* **Language:** Python
* **Deep Learning & Tuning:** TensorFlow, Keras (`Conv2D`, `MaxPool2D`, `MobileNetV2`, `VGG16`, `ResNet50`), Keras Tuner
* **Data & Visualization:** NumPy, PIL (Pillow), Matplotlib, Kaggle API

---

### 🚀 How to Run
1. Open the notebook in **Google Colab** (GPU runtime recommended).
2. Upload your personal `kaggle.json` API token when prompted to download the dataset automatically via the Kaggle CLI.
3. Choose your desired architecture at the top of the notebook by setting one flag to `True` (e.g., `USE_CustomConvulation = True`).
4. Run all cells sequentially to visualize sample images, apply data augmentation, train the model, and evaluate classification performance.
