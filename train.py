from model import build_generator
import os

generator = build_generator()
os.makedirs("checkpoints", exist_ok=True)
generator.save("checkpoints/generator.h5")

print("Model initialized and saved to checkpoints/")
