# Indian Sign Language (ISL) Recognition System

A real-time Indian Sign Language (ISL) recognition system built using **Swin Transformers** and **MediaPipe Hand Tracking**. This project enables real-time translation of ISL gestures into text through a webcam interface.

## 🚀 Features
- **Real-Time Recognition**: High-speed inference using Swin Transformer Tiny.
- **Dynamic Hand Tracking**: Powered by MediaPipe for stable Region of Interest (ROI) extraction.
- **Visual Feedback**: Real-time confidence scores, stability bars, and a 3-second confirmation timer.
- **Customizable**: Supports 35 classes (1-9, A-Z).

## 📊 Dataset
The dataset used for this project is hosted on Hugging Face:
👉 **[Indian Sign Language Dataset (Hugging Face)](https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset/tree/main)**

> [!NOTE]
> Please download the dataset and place it in a folder named `Indian/` in the project root if you wish to retrain the model.

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd project
   ```

2. **Set up a virtual environment (Optional but recommended)**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### 1. Run the GUI
To start the real-time recognition system:
```bash
python isl_gui.py
```
Or use the provided batch file (Windows):
```bash
start_gui.bat
```

### 2. Training
To train the model from scratch:
1. Ensure the dataset is in the `Indian/` folder.
2. Run the training script:
   ```bash
   python isl_swin_training.py
   ```

## 🏗️ Model Architecture
- **Backbone**: Swin Transformer Tiny (`swin_tiny_patch4_window7_224`)
- **Input Size**: 224x224
- **Classes**: 35 (Numbers 1-9 and Letters A-Z)

## 📄 License
[MIT License](LICENSE) (or specify your license)
