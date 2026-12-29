[saudi_date_varieties_classification_readme.md](https://github.com/user-attachments/files/36970538/saudi_date_varieties_classification_readme.md)
# 🌴 Saudi Date Varieties Classification Using Deep Learning

**Project Documentation & Technical Report**  
*Computer Vision | Transfer Learning | PyTorch | ONNX Deployment*

---

## 1. Project Overview

This project implements an end-to-end Deep Learning computer vision pipeline to automatically classify images of Saudi date fruits (**تمر**) into **9 distinct varieties**. Designed as a comprehensive deep learning workflow, the notebook guides users through every core stage of modern image classification:

- Data downloading and exploration
- Train/validation/test splitting
- Image preprocessing and data augmentation
- Building a custom Convolutional Neural Network (CNN) from scratch
- Applying Transfer Learning and Fine-Tuning using three pretrained architectures
- Handling class imbalance
- Evaluating models with comprehensive metrics and confusion matrices
- Comparing inference speed and model size
- Testing on new photos (and optionally via live camera)
- Exporting the best model to **ONNX** format for deployment

---

## 2. Problem Description

Saudi Arabia produces numerous varieties of date fruits, many of which share very similar visual characteristics such as color, shape, texture, and size. Manual sorting and identification by visual inspection can be time-consuming, subjective, and prone to human error—especially for visually similar varieties.

Additionally, the real-world dataset exhibits class imbalance (with an imbalance ratio of **1.96** between the most frequent variety, **Sokari** with 264 images, and the least frequent variety, **Medjool** with 135 images). The objective of this project is to build, optimize, and compare deep learning models capable of accurately distinguishing among the 9 Saudi date varieties while balancing classification accuracy, inference latency, and model size.

---

## 3. Dataset & Models Used

### Dataset
The project uses the Kaggle dataset **"Date Fruit Image Dataset in Controlled Environment"** (`wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment`), downloaded via `kagglehub`.

- **Total Images:** 1,658 images (downloaded as a 3.11 GB archive).
- **Number of Classes:** 9 Saudi date varieties.
- **Image Preprocessing:** Resized to `224 × 224` pixels and normalized using ImageNet mean (`[0.485, 0.456, 0.406]`) and std (`[0.229, 0.224, 0.225]`).
- **Imbalance Ratio:** `1.96` (Most frequent: Sokari – 264 images; Least frequent: Medjool – 135 images).

| Date Variety (Class) | Number of Images |
| :--- | :---: |
| **Ajwa** | 175 |
| **Galaxy** | 190 |
| **Medjool** | 135 |
| **Meneifi** | 232 |
| **Nabtat Ali** | 177 |
| **Rutab** | 146 |
| **Shaishe** | 171 |
| **Sokari** | 264 |
| **Sugaey** | 168 |

### Models Used
The project pipeline designs and compares:
- **Custom CNN:** A convolutional neural network built and trained from scratch as a baseline (Steps 8–9).
- **Three Pretrained Models (Transfer Learning):** Three pretrained `torchvision` architectures used first as Frozen Feature Extractors (Steps 10–11) and subsequently optimized with Fine-Tuning (Step 13).  
  > *Note: The exact architecture names are specified inside the `# TODO` exercise cells in Steps 10–13 of the notebook.*

---

## 4. Workflow / Architecture

The notebook follows a structured 19-step deep learning workflow:

| Steps | Description |
| :--- | :--- |
| **Steps 1–2** | Environment setup (GPU/CPU detection, random `seed=42`, hyperparameters) and downloading the dataset from Kaggle via `kagglehub`. |
| **Steps 3–4** | Exploratory Data Analysis (EDA): counting images per variety, plotting class distribution, computing the imbalance ratio (`1.96`), and displaying sample images. |
| **Step 5** | Splitting the dataset into Training, Validation, and Test sets. |
| **Step 6** | Image preprocessing (Resize to `224×224`, ImageNet Normalization) and Data Augmentation. |
| **Step 7** | Creating PyTorch DataLoaders (`batch_size = 32`). |
| **Steps 8–9** | Building and training a Custom CNN model from scratch. |
| **Steps 10–11** | Implementing 3 pretrained models using Transfer Learning (Frozen Feature Extractor approach). |
| **Step 12** | Addressing Class Imbalance across the 9 date varieties. |
| **Step 13** | Fine-Tuning the pretrained models for improved accuracy. |
| **Step 14** | Model evaluation using Accuracy, Precision, Recall, and Macro-F1. |
| **Step 15** | Generating and analyzing Confusion Matrices to inspect misclassifications. |
| **Step 16** | Comparing all trained models by performance, Inference Time, and Model Size. |
| **Step 17** | Testing the best model on new unseen photos. |
| **Step 18 (Bonus)** | Real-time live camera classification. |
| **Step 19** | Deployment preparation by exporting the selected model to ONNX format. |

---

## 5. Results & Evaluation

In the attached notebook, only **Steps 1–4** have been executed so far (confirming the hardware environment, downloading the 1,658 images across 9 classes, and analyzing the `1.96` imbalance ratio). Because Steps 6–16 are structured as interactive `# TODO` coding cells that have not yet been executed in the attached file, final numerical training metrics (Accuracy, Precision, Recall, Macro-F1, Inference Time, and Model Size) are not present yet.

Once executed, the evaluation framework in Steps 14–16 will measure and compare:
- **Classification Metrics:** Accuracy, Precision, Recall, and Macro-F1 score (via `scikit-learn`).
- **Error Analysis:** Confusion Matrix visualization to identify which visually similar Saudi date varieties are most frequently confused.
- **Efficiency & Deployment Metrics:** Inference Time per image/batch and Model Size (stored in the `trained_models` dictionary).

---

## 6. Technologies Used

- **Deep Learning & Computer Vision:** PyTorch (`torch`), Torchvision (`torchvision`), OpenCV (`opencv-python`), Pillow (`PIL`).
- **Data Handling & Evaluation:** NumPy, Pandas, scikit-learn (`train_test_split`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`).
- **Visualization & Utilities:** Matplotlib, Seaborn, tqdm, `IPython.display`.
- **Dataset Access:** `kagglehub`.
- **Model Deployment:** ONNX (`onnx`) and ONNX Runtime (`onnxruntime`).
- **Environment:** Google Colab (recommended T4 GPU) or local Python environment (supports CUDA, MPS, or CPU).

---

## 7. How to Run the Project

1. Open the Jupyter notebook in **Google Colab** (recommended) or a local Python environment.
2. Enable GPU acceleration in Colab via: `Runtime → Change runtime type → T4 GPU` (or uncomment the MPS/CUDA detection cell in Step 1 if running locally).
3. If running locally, uncomment and execute the installation command in Step 1:
   ```bash
   %pip install torch torchvision scikit-learn pandas matplotlib seaborn pillow tqdm kagglehub onnx onnxruntime opencv-python
   ```
4. In Step 2, adjust `KAGGLEHUB_CACHE` if running locally (change `/content/data` to `./data`). If prompted for Kaggle authentication, run `kagglehub.login()` in a new cell and re-run the download cell.
5. Run **Steps 1–5** sequentially from top to bottom using `Shift + Enter` (these cells are already complete).
6. From **Step 6** onward, complete each `# TODO` cell by replacing the `___` placeholders with the required code (using the collapsible Solution hints if needed) and write your observations in Steps 15 and 16.
7. Run **Step 19** to export the final trained model to ONNX format for deployment.

---

## 8. Future Improvements

- **Real-World / Uncontrolled Environments:** Expand the dataset beyond controlled studio backgrounds to include photos taken in natural lighting, varied angles, and real-world market/farm conditions.
- **Hyperparameter Optimization & Longer Training:** Increase `EPOCHS` (currently set to `5` for quick experimentation) and tune learning rates, optimizers, schedulers, and batch sizes.
- **Additional Varieties & Data Balancing:** Include more Saudi date varieties and collect additional samples for underrepresented classes like Medjool (135 images) and Rutab (146 images) to reduce the `1.96` imbalance ratio.
- **Web / Mobile Application Deployment:** Deploy the exported ONNX model inside a lightweight mobile app (e.g., Flutter) or web service (e.g., FastAPI) for real-time consumer and agricultural sorting use.
- **Explainability (XAI):** Integrate Grad-CAM or attention heatmaps to visualize which fruit regions (color, texture, shape) drive each model prediction.

---

## Acknowledgements
- **SDAIA Academy**
- [SDAIA Academy GitHub Repository](#) *((https://github.com/SDAIAAcademy))*
