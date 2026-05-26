import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ===================== Model Definition =====================
class ResNetCIFAR100(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        backbone = models.resnet50(weights=None)

        self.layer0  = nn.Sequential(*list(backbone.children())[:4])
        self.layer1  = backbone.layer1
        self.layer2  = backbone.layer2
        self.layer3  = backbone.layer3
        self.layer4  = backbone.layer4
        self.avgpool = backbone.avgpool

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


# ===================== CIFAR-100 Classes =====================
CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea',
    'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
]

# ===================== Preprocessing =====================
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ===================== Load Model =====================
@st.cache_resource
def load_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetCIFAR100(num_classes=100)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

# ===================== Inference =====================
def predict(image: Image.Image, model, device, top_k: int = 5):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)
        top_probs, top_indices = torch.topk(probs, top_k)

    results = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        results.append({
            "class": CIFAR100_CLASSES[idx.item()].replace("_", " ").title(),
            "confidence": round(prob.item() * 100, 2)
        })
    return results

# ===================== Streamlit UI =====================
st.set_page_config(
    page_title="CIFAR-100 Classifier",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 CIFAR-100 Image Classifier")
st.markdown("**ResNet50 Transfer Learning** — can detect 100 different classes")
st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    model_file = 'best_model.pth' 
    top_k = st.slider("No. of predictions to be shown", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown("CIFAR-100")

# Main area
uploaded_image = st.file_uploader("📤 Upload image here", type=["jpg", "jpeg", "png", "webp"])

if uploaded_image:
    try:
        model, device = load_model(model_file)

        image = Image.open(uploaded_image).convert("RGB")

        col1, col2 = st.columns([1, 1.5])
        with col1:
            st.image(image, caption="Uploaded image", use_container_width=True)

        with col2:
            with st.spinner("🧠 Processing the image..."):
                predictions = predict(image, model, device, top_k)

            st.subheader("📊 Results")
            for i, pred in enumerate(predictions):
                label = pred["class"]
                conf = pred["confidence"]
                if i == 0:
                    st.success(f"🥇 **{label}** — {conf}%")
                else:
                    st.progress(conf / 100, text=f"{label} — {conf}%")

    except FileNotFoundError:
        st.error("❌ File 'best_model.pth' not found — make sure it's in the same folder as app.py")
    except Exception as e:
        st.error(f"❌ Error: {e}")

else:
    st.info("📤 Upload the image to start")
    st.markdown("""
    ### 🗂️ Supported classes (Examples)
    `apple` · `bear` · `bicycle` · `bus` · `butterfly` · `castle` · `dinosaur` 
    · `dolphin` · `elephant` · `forest` · `lion` · `motorcycle` · `mountain` 
    · `rocket` · `shark` · `snake` · `tiger` · `whale` ...
    """)
