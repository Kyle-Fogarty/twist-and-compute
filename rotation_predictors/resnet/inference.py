import torch
import glob
import os
import argparse
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from src.model import OrientationClassifier

def get_latest_checkpoint(log_dir="./lightning_logs"):
    # Find latest version
    versions = sorted(glob.glob(os.path.join(log_dir, "version_*")), key=os.path.getmtime, reverse=True)
    if not versions:
        raise FileNotFoundError(f"No version directories found in {log_dir}")
    
    latest_version = versions[0]
    checkpoints = glob.glob(os.path.join(latest_version, "checkpoints", "*.ckpt"))
    if not checkpoints:
         raise FileNotFoundError(f"No checkpoints found in {latest_version}")
    
    # Return first checkpoint (usually there's one best or last)
    return checkpoints[0]

def predict(image_path, model_path=None):
    if model_path is None:
        model_path = get_latest_checkpoint()
        print(f"Loading model from {model_path}")

    # Load model
    model = OrientationClassifier.load_from_checkpoint(model_path)
    model.eval()
    model.freeze()

    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load Image
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)

    # Predict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    input_tensor = input_tensor.to(device)
    
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        
    classes = ["0°", "90° (CCW)", "180°", "270° (CCW)"]
    print(f"Prediction: {classes[pred_idx]} (Confidence: {probs[0][pred_idx]:.2f})")
    
    return pred_idx, probs

def test_rotations(image_path, model_path=None):
    if model_path is None:
        model_path = get_latest_checkpoint()
        
    print(f"\n--- Testing all rotations for {image_path} ---")
    
    # Load Image
    original_img = Image.open(image_path).convert('RGB')
    
    # Rotations to test (degrees, class_idx)
    # 0 -> class 0
    # 90 (CCW) -> class 1
    # 180 -> class 2
    # 270 (CCW) -> class 3
    test_cases = [
        (0, 0),
        (90, 1),
        (180, 2),
        (270, 3)
    ]
    
    # Load model once
    model = OrientationClassifier.load_from_checkpoint(model_path)
    model.eval()
    model.freeze()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    classes = ["0°", "90° (CCW)", "180°", "270° (CCW)"]

    for deg, expected_cls in test_cases:
        # Rotate
        # PIL rotate is CCW by default.
        # We want to simulate the image being "rotated by X degrees" relative to upright.
        # So providing the image rotated by 90 deg CCW should result in label 1 (90 deg CCW).
        rotated_img = original_img.rotate(deg, expand=True)
        
        # Predict
        input_tensor = transform(rotated_img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            
        success = (pred_idx == expected_cls)
        mark = "✓" if success else "✗"
        print(f"Input Rotated: {deg:<3}° | Expected: {classes[expected_cls]:<10} | Predicted: {classes[pred_idx]:<10} | Confidence: {probs[0][pred_idx]:.2f} {mark}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--test_rotations", action="store_true", help="Test all 4 rotations on the image")
    args = parser.parse_args()
    
    if args.test_rotations:
        test_rotations(args.image, args.checkpoint)
    else:
        predict(args.image, args.checkpoint)
