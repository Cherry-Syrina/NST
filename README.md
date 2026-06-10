# 🎨 Neural Style Transfer — AdaIN

Transform your photos into artwork using the power of deep learning!  
Upload a **content image** + a **style image** and get a beautifully stylized result. ✨

🔗 **Live Demo:** [Try it on Hugging Face Spaces](https://huggingface.co/spaces/CherrySerina/ai-nst-project)

---

## 🖼️ What is Neural Style Transfer?

Neural Style Transfer (NST) is a technique that applies the artistic style of one image to the content of another. This project uses **AdaIN (Adaptive Instance Normalization)** — a fast and efficient approach that produces stunning results in seconds.

> For example: take a photo of a city + a Van Gogh painting → get a Van Gogh-styled city photo!

---

## ✨ Features

- 🖼️ Upload any content image and style image
- 🎛️ Control style strength with an **Alpha slider** (0 = original, 1 = full style)
- ⚡ Fast inference using VGG Encoder + custom trained Decoder
- 🖥️ Clean Gradio web interface
- 📸 Sample content & style images included

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch |
| Style Transfer | AdaIN (Adaptive Instance Normalization) |
| Encoder | VGG-19 (normalised) |
| Decoder | Custom trained |
| Web Interface | Gradio |
| Deployment | Hugging Face Spaces |

---

## 📁 Project Structure

```
├── app.py                            # Main Gradio app
├── utils/
│   ├── models.py                     # VGGEncoder & Decoder architecture
│   └── utils.py                      # AdaIN & helper functions
├── vgg_normalised.pth                # VGG encoder pretrained weights
├── experiment/
│   └── final_exp/
│       └── decoder_final.pth         # Trained decoder weights
├── content_data/                     # Sample content images
├── style_data/                       # Sample style images
└── requirements.txt
```

---

## ⚙️ Run Locally

```bash
# Clone the repo
git clone https://github.com/Cherry-Syrina/NST.git
cd NST

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
# Open http://localhost:7860
```

---

## 🧠 How AdaIN Works

AdaIN aligns the mean and variance of content features with those of style features:

```
AdaIN(x, y) = σ(y) * ((x - μ(x)) / σ(x)) + μ(y)
```

Where `x` is the content feature map and `y` is the style feature map.  
This simple operation transfers style without losing content structure!

---

## 💡 Tips for Best Results

- Use **high-contrast, colorful** images as style
- Alpha = **1.0** → full artistic style
- Alpha = **0.5** → subtle blend of content + style
- Works best with **clear, well-lit** content images

---

Made with ❤️ by Sushma Shukla
