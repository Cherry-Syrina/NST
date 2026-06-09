import os
import torch
import gradio as gr
import spaces
from PIL import Image
from torchvision import transforms

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

# ── Model loading ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

encoder = VGGEncoder(os.path.join(BASE_DIR, 'vgg_normalised.pth')).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(torch.load(
    os.path.join(BASE_DIR, 'experiment', 'final_exp', 'decoder_final.pth'),
    map_location=device
))
encoder.eval()
decoder.eval()

# ── Transforms ────────────────────────────────────────────────
img_transform = transforms.Compose([
    transforms.Resize(512),
    transforms.ToTensor()
])

def tensor_to_pil(tensor):
    tensor = tensor.cpu().clone().squeeze(0).clamp(0, 1)
    return transforms.ToPILImage()(tensor)

# ── Core inference (runs on ZeroGPU) ──────────────────────────
@spaces.GPU
def style_transfer(content_img: Image.Image, style_img: Image.Image, alpha: float):
    content_tensor = img_transform(content_img).unsqueeze(0).to(device)
    style_tensor   = img_transform(style_img).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats  = encoder(content_tensor, is_test=True)
        style_feats    = encoder(style_tensor,   is_test=True)
        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)
        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats
        stylized_img   = decoder(stylized_feats)

    return tensor_to_pil(stylized_img)

# ── Example images ────────────────────────────────────────────
content_examples = [
    os.path.join(BASE_DIR, "content_data", f)
    for f in os.listdir(os.path.join(BASE_DIR, "content_data"))
    if f.endswith(('.jpg', '.jpeg', '.png'))
][:4]

style_examples = [
    os.path.join(BASE_DIR, "style_data", f)
    for f in os.listdir(os.path.join(BASE_DIR, "style_data"))
    if f.endswith(('.jpg', '.jpeg', '.png'))
][:4]

# ── Gradio UI ─────────────────────────────────────────────────
with gr.Blocks(title="Neural Style Transfer") as demo:
    gr.Markdown("""
    # 🎨 Neural Style Transfer
    Upload a **content image** and a **style image** — get an artistic stylized result!  
    Uses **AdaIN (Adaptive Instance Normalization)** with a VGG encoder.
    """)

    with gr.Row():
        with gr.Column():
            content_input = gr.Image(type="pil", label="📷 Content Image")
            gr.Examples(examples=content_examples, inputs=content_input, label="Sample Content Images")

        with gr.Column():
            style_input = gr.Image(type="pil", label="🎨 Style Image")
            gr.Examples(examples=style_examples, inputs=style_input, label="Sample Style Images")

    with gr.Row():
        alpha_slider = gr.Slider(
            minimum=0.0, maximum=1.0, value=1.0, step=0.05,
            label="Alpha (Style Strength) — 0 = original content, 1 = full style"
        )

    run_btn = gr.Button("✨ Transfer Style!", variant="primary")
    output_img = gr.Image(type="pil", label="🖼️ Stylized Output")

    run_btn.click(
        fn=style_transfer,
        inputs=[content_input, style_input, alpha_slider],
        outputs=output_img
    )

    gr.Markdown("""
    ---
    **Tips:**
    - Alpha = 1.0 → full artistic style
    - Alpha = 0.5 → blend of content + style
    - Best results with clear, high-contrast style images
    """)

    gr.Markdown("Made with ❤️ by Sushma Shukla")

if __name__ == "__main__":
    demo.launch()