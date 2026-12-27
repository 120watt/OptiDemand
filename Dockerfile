# Use a lightweight Python base image
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Install only the necessary libraries for inference
RUN pip install torch numpy

# Copy the inference script and the trained model weights
COPY inference_engine.py .
COPY optidemand_heavy_lstm.pth .

# Run the inference engine when the container starts
CMD ["python", "inference_engine.py"]