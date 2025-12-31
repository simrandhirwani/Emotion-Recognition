# 🎭 Facial Emotion Recognition System

A Deep Learning based web application that detects human facial expressions in real-time. Built using **Flask**, **OpenCV**, and **TensorFlow (Keras)**.

## 🚀 Features
* **Live Webcam Detection:** Real-time emotion classification using video feed.
* **Image Analysis:** Upload any image to detect the dominant emotion.
* **7 Emotion Classes:** Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
* **Responsive UI:** Professional interface built with HTML/CSS.

## 🛠️ Tech Stack
* **Frontend:** HTML5, CSS3
* **Backend:** Flask (Python)
* **Computer Vision:** OpenCV
* **Deep Learning:** TensorFlow, Keras (CNN Architecture)

## ⚙️ Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/Emotion-Detection.git](https://github.com/YOUR_USERNAME/Emotion-Detection.git)
    cd Emotion-Detection
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    python app.py
    ```

4.  **Open Localhost:**
    Go to `http://127.0.0.1:5000` in your browser.

## 🧠 Model Details
The model utilizes a **Convolutional Neural Network (CNN)** architecture trained on the **FER-2013** dataset. It consists of multiple Conv2D, BatchNormalization, and MaxPooling layers to extract facial features efficiently.