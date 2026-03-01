# Image Colorization using Pix2Pix GAN

## Setup Instructions

1. Create virtual environment:
   python -m venv venv
   venv\Scripts\activate  (Windows)

2. Install dependencies:
   pip install -r requirements.txt

3. Initialize model:
   python train.py

4. Run Streamlit app:
   streamlit run app.py

Place your training images inside:
dataset/train/

Place testing images inside:
dataset/test/

Model weights will be saved in:
checkpoints/generator.h5
