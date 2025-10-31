import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from src.model import AttentionResNet

st.set_page_config(page_title="Diabetic Retinopathy Classifier", layout="centered")

st.title("Diabetic Retinopathy Classification ")
st.write("Upload a retinal fundus image to classify its disease severity level.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AttentionResNet()
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

classes = ['Healthy', 'Mild DR', 'Moderate DR', 'Proliferate DR', 'Severe DR']

uploaded_file = st.file_uploader("Upload Retina Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        pred = torch.argmax(outputs, 1).item()
        st.success(f"**Prediction:** {classes[pred]} ")
