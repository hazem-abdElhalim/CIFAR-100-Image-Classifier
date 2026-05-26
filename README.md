# 🔍 CIFAR-100 Image Classifier

A deep learning image classification project built using **PyTorch**, **ResNet50 Transfer Learning**, and **Streamlit**.

The model is trained on the **CIFAR-100 dataset**, which contains 100 different object categories. Users can upload an image through a simple web interface, and the model will predict the most likely classes along with their confidence scores.

## 🚀 Features

- ResNet50-based architecture with transfer learning
- Classification of 100 CIFAR-100 categories
- Top-K prediction visualization
- Interactive Streamlit web application
- GPU/CPU inference support
- Easy deployment using ngrok

## 🧠 Model Architecture

- Backbone: ResNet50
- Framework: PyTorch
- Input Size: 224 × 224 RGB Images
- Output: 100 Classes
- Classification Head:
  - Linear (2048 → 512)
  - Batch Normalization
  - ReLU Activation
  - Dropout (0.4)
  - Linear (512 → 100)

## 📊 Dataset

The project uses the CIFAR-100 dataset, which contains:

- 60,000 color images
- 100 object categories
- 600 images per class
- Image size: 32 × 32 pixels

Examples of classes include:

`Apple`, `Bear`, `Bicycle`, `Bus`, `Butterfly`, `Castle`, `Dinosaur`, `Dolphin`, `Elephant`, `Lion`, `Mountain`, `Rocket`, `Shark`, `Tiger`, and many more.

## 🎯 Inference

After uploading an image, the application:

1. Resizes the image to 224 × 224
2. Applies ImageNet normalization
3. Runs inference using the trained ResNet50 model
4. Returns the Top-K predictions with confidence scores

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- PIL (Pillow)
- NumPy

## 📷 Web Application

The Streamlit interface allows users to:

- Upload an image
- Run model inference instantly
- View the Top-K predictions
- Visualize confidence scores in a user-friendly format

## 🌟 Future Improvements

- Model explainability using Grad-CAM
- ONNX/TorchScript optimization
- Docker deployment
- Hugging Face Spaces deployment
- Model performance dashboard

## 📄 License

This project is intended for educational and research purposes.