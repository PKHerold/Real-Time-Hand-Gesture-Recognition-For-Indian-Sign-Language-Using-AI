import os
import torch
import timm
from torchvision import transforms
from PIL import Image

MODEL_NAME = "swin_tiny_patch4_window7_224"
NUM_CLASSES = 35
MODEL_PATH = r"isl_results\best_model.pth"

CLASS_NAMES = ['1', '2', '3', '4', '5', '6', '7', '8', '9',
               'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
               'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
               'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

def load_model():
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict_image(image_path, model):
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return

    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_t)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    pred_class = CLASS_NAMES[pred_idx.item()]
    print("----- Prediction Result -----")
    print("Image:", image_path)
    print("Predicted Class:", pred_class)
    print("Confidence:", round(conf.item(), 4))

if __name__ == "__main__":
    model = load_model()
    predict_image(r"C:\Users\Lenovo\OneDrive\Desktop\UROP\WhatsApp Image 2025-12-06 at 11.45.05_73968fe3.jpg", model)
