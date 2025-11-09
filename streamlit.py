import torch
from torchvision import transforms
import streamlit as st
from PIL import Image
import io
from huggingface_hub import hf_hub_download
import sys
import os

@st.cache_resource
def download_model_file():
    model_file = hf_hub_download(
        repo_id="hajar001/fast-neural-style-transfer",
        filename="style_transfer_model.py"
    )
    model_dir = os.path.dirname(model_file)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    return model_file

@st.cache_resource
def load_style_transfer_model(device):
    download_model_file()
    
    from style_transfer_model import StyleTransferNet
    
    model = StyleTransferNet.from_pretrained("hajar001/fast-neural-style-transfer")
    model = model.to(device)
    model.eval()
    return model

def stylize_image(content_image, model, device):
    """
    Stylize an uploaded image using the neural style transfer model
    
    Args:
        content_image: PIL Image or file-like object
        model: StyleTransferNet model
        device: torch device
    
    Returns:
        PIL Image of stylized result
    """
    transform = transforms.Compose([
        transforms.Resize((256, 256)),  
        transforms.ToTensor(),
    ])
    
    with torch.no_grad():
        if not isinstance(content_image, Image.Image):
            test_image = Image.open(content_image).convert("RGB")
        else:
            test_image = content_image.convert("RGB")
        
        test_tensor = transform(test_image).unsqueeze(0).to(device)
        
        stylized_tensor = model(test_tensor)
        
        denorm = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
        stylized_tensor = denorm(stylized_tensor[0])
        stylized_tensor = torch.clamp(stylized_tensor, 0, 1)
    
        stylized_img = transforms.ToPILImage()(stylized_tensor.cpu())
        
    return stylized_img

def main():
    st.set_page_config(
        page_title="Neural Style Transfer",
        page_icon="",
        layout="centered"
    )
    
    st.title("Neural Style Transfer")
    st.write("Upload an image and apply artistic style transfer using a deep neural network")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    with st.spinner("Loading model from Hugging Face..."):
        try:
            model = load_style_transfer_model(device)
            st.success(f"Model loaded successfully on {device}")
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            st.stop()
    
    st.subheader("Upload Content Image")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload an image to apply style transfer"
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            original_image = Image.open(uploaded_file)
            st.image(original_image, use_container_width=True)
        
        if st.button("Stylize Image", type="primary", use_container_width=True):
            with st.spinner("Applying style transfer... This may take a moment"):
                try:
                    uploaded_file.seek(0)
                    
                    stylized_image = stylize_image(uploaded_file, model, device)
                    
                    with col2:
                        st.subheader("Stylized Image")
                        st.image(stylized_image, use_container_width=True)
                    
                    st.subheader("Download Result")
                    buf = io.BytesIO()
                    stylized_image.save(buf, format="PNG")
                    buf.seek(0)
                    
                    st.download_button(
                        label="⬇️Download Stylized Image",
                        data=buf.getvalue(),
                        file_name="stylized_image.png",
                        mime="image/png",
                        use_container_width=True
                    )
                    
                    st.success(" Style transfer complete!")
                    
                except Exception as e:
                    st.error(f"Error during stylization: {str(e)}")
    else:
        st.info("Please upload an image to get started")
    
    st.divider()
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.link_button(
            "🤗 View Model on Hugging Face",
            "https://huggingface.co/hajar001/fast-neural-style-transfer",
            use_container_width=True
        )

if __name__ == "__main__":
    main()