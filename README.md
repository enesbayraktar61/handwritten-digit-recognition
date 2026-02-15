# handwritten_digit_recognition (Computer Vision)

This project builds a Convolutional Neural Network (CNN) to recognize handwritten digits (0–9) from the MNIST dataset.

The trained model is deployed as a Streamlit web application on Hugging Face Spaces.

---

## Project Overview

- **Problem Type:** Image Classification (Computer Vision)
- **Dataset:** MNIST (28x28 grayscale images)
- **Model:** Convolutional Neural Network (CNN)
- **Classes:** 10 digits (0–9)
- **Deployment:** Streamlit app on Hugging Face Spaces

---

## Dataset

Each image is represented as:
- 28x28 pixels (grayscale)
- 784 pixel intensity values

Target labels:
- digits from 0 to 9

This project uses MNIST via `fetch_openml`.

---

## Project Structure

handwritten_digit_recognition/
├── app.py
├── requirements.txt
├── models/
│ ├── mnist_cnn_model.h5
│ └── class_labels.json (optional)
├── notebooks/
│ └── handwritten_digit_recognition.ipynb
└── README.md

---


---

## Methodology

### EDA
- Explored dataset shape and class distribution
- Visualized sample digits

### Preprocessing
- Converted labels to integers
- Train/test split with stratification
- Reshaped images to (28, 28, 1)
- Normalized pixel values to range [0, 1]
- One-hot encoded labels

### Modeling
- Built a CNN with convolution + pooling layers
- Trained the model and monitored validation performance
- Evaluated accuracy on the test set

---

## Results

The trained CNN achieved strong performance on the MNIST test set (≈98%+ accuracy).

---

## Deployment

The Streamlit app supports:
- Uploading an image (PNG/JPG)
- Preprocessing to MNIST format (grayscale + resize to 28x28)
- Predicting the digit and showing class probabilities

Saved artifacts:
- `mnist_cnn_model.h5`

---

Conclusion

This project demonstrates an end-to-end computer vision workflow:
data preparation, CNN training, model evaluation, saving the trained model, and deployment via Streamlit.


---

Future Improvements

Add a drawing canvas for direct digit input

Data augmentation for improved robustness

Hyperparameter tuning and deeper CNN architectures

---

## How to Run Locally

```bash
git clone https://github.com/enesbayraktar61/handwritten-digit-recognition.git
cd handwritten-digit-recognition
pip install -r requirements.txt
streamlit run app.py
