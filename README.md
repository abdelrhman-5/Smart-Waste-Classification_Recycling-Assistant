# Smart Waste Classification and Recycling Assistant

Professional project README for the research & demo code included in this repository.

---

## Project Overview

This project investigates automated waste classification using image-based machine learning and complementary techniques to improve robustness and deployment readiness. The primary deliverables include:

- Classification experiments comparing MobileNetV2 transfer learning and a custom CNN (TensorFlow / Keras).
- A denoising autoencoder (PyTorch) to clean noisy inputs prior to classification.
- GAN (conditional DCGAN-style) pipelines to synthesize class-conditional images for augmentation.
- A CLIP-based multimodal pipeline combining image + short text embeddings for classification (PyTorch + Hugging Face Transformers).
- A YOLO conversion & training notebook for object detection use-cases.
- A Streamlit demo app to load trained models and run single-image inference.

Author: Abdelrhman Wael Ahmeda

---

## Repository layout

Root folder: `/Users/mac/Desktop/Smart Waste Classification and Recycling Assistant`

- `Deep Learning & CNNs/` — classification notebooks and model checkpoints
  - MobileNetV2 and custom_CNN training notebooks and saved `.h5` models
- `Denoising Autoencoder/` — PyTorch notebook and denoiser checkpoints & outputs
- `GANs/` — GAN training notebook, checkpoints, and generated samples
- `Multimodal Extension/` — CLIP embedding + multimodal classifier notebook
- `YOLO/` — dataset conversion and YOLO training notebook (optional)
- `streamlit_app.py` — Streamlit demo app for inference and quick inspection
- `report_Abdelrhman_Wael_Ahmeda.ipynb` — consolidated project report and README-level summary
- `README.md` — this file

Note: The file tree may contain additional artifacts (runs/, outputs/, checkpoints/) produced by executing the notebooks.

---

## Dataset

Primary dataset: Garbage Classification (Kaggle)

Expected layout (top-level path used in notebooks):

/kaggle/input/garbage-classification/

├── Garbage classification/        # (sometimes an inner folder with same name)
│   ├── cardboard/                 # image files inside
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
│
├── one-indexed-files-notrash_train.txt
├── one-indexed-files-notrash_val.txt
├── one-indexed-files-notrash_test.txt
├── one-indexed-files.txt
├── zero-indexed-files.txt

Six classes used by the experiments: `cardboard, glass, metal, paper, plastic, trash`.

Notes:
- Notebooks implement logic to auto-detect the inner "Garbage classification" folder where present.
- Several notebooks can use provided split list files if available; otherwise they fall back to a stratified random split.

---

## Environment & Requirements

Create an environment and install core packages. Separate environments are recommended for TensorFlow (classification / Streamlit) and PyTorch (denoiser / GANs / CLIP) if you face dependency conflicts.

Example (single environment, CPU):

```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install streamlit pillow numpy matplotlib seaborn scikit-learn opencv-python tqdm
pip install tensorflow            # or tensorflow-cpu as required
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers[torch]   # for CLIP
pip install ultralytics           # only if running YOLO notebook
```

For GPU-enabled runs, install the GPU builds of TensorFlow and PyTorch that match your CUDA version.

---

## Quick start

1. Place the dataset at the path expected by the notebooks or update `INPUT_ROOT` / `ROOT_PATH` variables used across notebooks.
2. Inspect `report_Abdelrhman_Wael_Ahmeda.ipynb` to review experiment organization, recommended cell order, and artifact locations.
3. Load and run the notebooks sequentially in this order (suggested):
   - `Deep Learning & CNNs` — prepare generators and train MobileNetV2 and custom CNN
   - `Denoising Autoencoder` — (optional) train denoiser and generate denoised outputs
   - `GANs` — (optional) train conditional GAN to synthesize augmentations
   - `Multimodal Extension` — compute CLIP embeddings and train multimodal classifier
   - `YOLO` — (optional) convert dataset and train detector
4. To run the demo UI:
   - Ensure `MobileNetV2.h5` and `custom_CNN.h5` are saved under `Deep Learning & CNNs/`.
   - Run: `streamlit run "./streamlit_app.py"`

---

## Running experiments — high-level notes

Classification (TensorFlow / Keras):
- MobileNetV2: input 224x224, pretrained ImageNet weights, include_top=False, custom dense head and training with early stopping.
- Custom CNN: input 150x150, Conv/Pool stack with Dense head; train from scratch with augmentation and dropout.
- Use ImageDataGenerator or tf.data for efficient I/O. Save final model using `model.save('MobileNetV2.h5')` or `custom_CNN.h5`.

Denoiser (PyTorch):
- ConvDenoiser encoder–decoder trained with MSELoss. Synthetic Gaussian noise + optional blur used in training.
- Save checkpoints and sample preview grids under `denoiser_out/`.

GANs (PyTorch):
- Conditional DCGAN-style generator and discriminator producing 64x64 samples.
- Save checkpoints and per-epoch sample grids; optionally generate N images per class and save under `gan_augmented/` for augmentation.

Multimodal (CLIP-based):
- Compute CLIP image and text embeddings, normalize and concatenate, then train a small MLP classifier on the concatenated features.
- Save embeddings and classifier checkpoint under `multimodal_clip/`.

YOLO extension:
- Convert classification dataset into YOLO format (full-image bounding boxes) and write `dataset.yaml` for training with Ultralytics YOLOv8.

---

## Streamlit demo app

Location: `streamlit_app.py` (project root)

Features:
- Load MobileNetV2 and Custom CNN `.h5` models and display a short model summary.
- Upload images or choose from sample images bundled in the project root.
- Run single-image inference for the loaded models and display predicted labels and probabilities.

Run the app:

```bash
streamlit run "/Users/mac/Desktop/Smart Waste Classification and Recycling Assistant/streamlit_app.py"
```

Notes:
- The app will attempt to load the `.h5` files from the configured paths. Update `MOBILENET_PATH` or `CUSTOMCNN_PATH` in the script if your layout differs.

---

## Evaluation & Reporting

- Numerical metrics (accuracy, precision/recall, f1, confusion matrices) are computed in the classification notebooks and saved as figures/CSV when requested.
- Use the evaluation cells in the notebooks to reproduce metrics. The report notebook (`report_Abdelrhman_Wael_Ahmeda.ipynb`) contains links and references to key cells for quick navigation.

---

## Reproducibility & Best Practices

- Fix seeds where possible (notebooks contain SEED settings) but expect some nondeterminism with GPU and multi-worker loaders.
- Record environment (`pip freeze > requirements.txt`) and hardware (GPU model, driver/CUDA versions) to reproduce exact timings and potentially model numerical differences.
- When using GAN-augmented data, validate generated samples before mixing with real data.
- For deployment on edge devices, benchmark and export models to TFLite or ONNX and apply pruning/quantization.

---

## Troubleshooting

- If TensorFlow import fails, ensure you installed `tensorflow` or `tensorflow-cpu` appropriate for your system.
- If PyTorch or transformers fail for multimodal notebooks, verify the correct `torch` wheel and `transformers` versions are installed.
- Common issues: file path mismatches. Check `INPUT_ROOT`, `OUT_ROOT`, and model paths used in notebooks and `streamlit_app.py`.

---

## Suggested Next Steps

1. Curate dataset: increase under-represented classes and verify labeling.
2. Fine-tune MobileNetV2 (unfreeze additional blocks) and evaluate with LR schedules.
3. Validate GAN samples via classifier-in-the-loop and human review before augmenting training.
4. Integrate denoiser in a preprocessing pipeline and consider joint training (denoiser + classifier).
5. Package the Streamlit app and models into a container image for reproducible demos.

---

## License & Contact

This project is provided for research and demonstration purposes. Contact: Abdelrhman Wael Ahmeda.

---

(End of README)