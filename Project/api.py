from fastapi import FastAPI, File, UploadFile
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import io

import keras
from keras.layers import Dense

# Load model


# Patch Dense to ignore quantization_config
original_init = Dense.__init__

def new_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    original_init(self, *args, **kwargs)

Dense.__init__ = new_init

app = FastAPI()
model = load_model("model\\MobileNetV2.h5",compile=False)

IMG_SIZE = 128
class_names = ["NORMAL", "PNEUMONIA"]

# Preprocessing function
def preprocess_image(image: Image.Image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image) / 255.0
    
    if image.shape[-1] == 4:  # RGBA → RGB
        image = image[..., :3]
    
    image = np.expand_dims(image, axis=0)
    return image

@app.get("/")
def home():
    return {"message": "Pneumonia Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    img = preprocess_image(image)
    
    preds = model.predict(img)[0]  # softmax output
    
    result = {
        "class": class_names[int(np.argmax(preds))],
        "probabilities": {
            class_names[i]: float(preds[i]) for i in range(len(class_names))
        }
    }
    
    return result