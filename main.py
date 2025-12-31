import os
import cv2
import numpy as np
from flask import Flask, render_template, Response, request, redirect, url_for
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, AveragePooling2D, Dropout, GlobalAveragePooling2D

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- 1. MODEL SETUP (The "Brain") ---
def build_model():
    model = Sequential([
        Conv2D(16, (7, 7), padding='same', input_shape=(48, 48, 1)), BatchNormalization(), Conv2D(16, (7, 7), padding='same'),
        BatchNormalization(), Activation('relu'), AveragePooling2D(pool_size=(2, 2)), Dropout(0.5),
        Conv2D(32, (5, 5), padding='same'), BatchNormalization(), Conv2D(32, (5, 5), padding='same'),
        BatchNormalization(), Activation('relu'), AveragePooling2D(pool_size=(2, 2)), Dropout(0.5),
        Conv2D(64, (3, 3), padding='same'), BatchNormalization(), Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(), Activation('relu'), AveragePooling2D(pool_size=(2, 2)), Dropout(0.5),
        Conv2D(128, (3, 3), padding='same'), BatchNormalization(), Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(), Activation('relu'), AveragePooling2D(pool_size=(2, 2)), Dropout(0.5),
        Conv2D(256, (3, 3), padding='same'), BatchNormalization(), Conv2D(7, (3, 3), padding='same'),
        GlobalAveragePooling2D(), Activation('softmax')
    ])
    return model

print("Loading Model...")
emotion_model = build_model()
emotion_model.load_weights("model.h5")
print("Model Loaded!")

emotion_dict = {0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy", 4: "Sad", 5: "Surprise", 6: "Neutral"}

# --- 2. WEBCAM LOGIC ---
def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success: break
        
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_detector.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y-50), (x+w, y+h+10), (0, 255, 0), 4)
            roi = gray_frame[y:y+h, x:x+w]
            
            # --- PREPROCESSING FIX ---
            resized = cv2.resize(roi, (48, 48))
            normalized = resized.astype('float32') / 255.0  # Normalize to 0-1
            cropped_img = np.expand_dims(np.expand_dims(normalized, -1), 0)
            
            prediction = emotion_model.predict(cropped_img, verbose=0)
            label = emotion_dict[int(np.argmax(prediction))]
            cv2.putText(frame, label, (x+5, y-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# --- 3. ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files: return redirect(request.url)
    file = request.files['file']
    if file.filename == '': return redirect(request.url)

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        # Process Image
        img = cv2.imread(filepath)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        result_text = "No Face Detected"
        
        # Predict on the first face found
        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            
            # --- PREPROCESSING FIX ---
            resized = cv2.resize(roi, (48, 48))
            normalized = resized.astype('float32') / 255.0  # Normalize to 0-1
            cropped_img = np.expand_dims(np.expand_dims(normalized, -1), 0)
            
            prediction = emotion_model.predict(cropped_img, verbose=0)
            result_text = emotion_dict[int(np.argmax(prediction))]
            
            # Draw on image for display
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.imwrite(os.path.join('static', 'result.jpg'), img)
            break
            
        return render_template('index.html', prediction=result_text, image_path='static/result.jpg')

if __name__ == "__main__":
    app.run(debug=True)