import cv2
from ultralytics import YOLO
import gradio as gr

# Load model
model = YOLO("yolov8n.pt")  # It will auto-download if not found

# Function to detect objects in image
def detect(image):
    results = model.predict(source=image, conf=0.5)
    result_image = results[0].plot()
    result_image = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    return result_image

# Gradio UI
demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="numpy"),
    outputs="image",
    title="YOLOv8n Object Detection",
    description="Upload an image to detect objects using YOLOv8n."
)

demo.launch()
