import gradio as gr
import requests
import matplotlib.pyplot as plt

API_URL = "http://127.0.0.1:8000/predict"

def predict(image):
    
    # Save image temporarily
    image.save("temp.jpg")
    
    with open("temp.jpg", "rb") as f:
        response = requests.post(API_URL, files={"file": f})
    
    result = response.json()
    
    probs = result["probabilities"]
    labels = list(probs.keys())
    values = list(probs.values())
    
    # Plot bar chart
    plt.figure()
    plt.bar(labels, values)
    plt.title(f"Prediction: {result['class']}")
    plt.ylabel("Probability")
    
    return result["class"], plt

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Text(label="Predicted Class"),
        gr.Plot(label="Class Probabilities")
    ],
    title="Pneumonia Detection"
)

interface.launch()