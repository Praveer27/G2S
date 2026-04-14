import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pickle
import pyttsx3
import threading
import time
from collections import deque

# -----------------------------
# Page config
# -----------------------------

st.set_page_config(
    page_title="ISL Gesture Translator - Flexible",
    page_icon="🤟",
    layout="wide"
)

# -----------------------------
# Load flexible model (126 features)
# -----------------------------

@st.cache_resource
def load_model():
    model = pickle.load(open("gesture_model_flexible.pkl", "rb"))
    scaler = pickle.load(open("scaler_flexible.pkl", "rb"))
    return model, scaler

model, scaler = load_model()

# -----------------------------
# Speech engine
# -----------------------------

engine = pyttsx3.init()
speech_lock = threading.Lock()

def speak(text):
    def run():
        if speech_lock.locked():
            return
        with speech_lock:
            engine.say(text)
            engine.runAndWait()
    threading.Thread(target=run).start()

# -----------------------------
# MediaPipe - FLEXIBLE (1 or 2 hands)
# -----------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,  # Support up to 2 hands
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -----------------------------
# Session state
# -----------------------------

if "sentence" not in st.session_state:
    st.session_state.sentence = []

if "last_gesture" not in st.session_state:
    st.session_state.last_gesture = None

if "last_time" not in st.session_state:
    st.session_state.last_time = time.time()

if "prediction_buffer" not in st.session_state:
    st.session_state.prediction_buffer = deque(maxlen=10)

# -----------------------------
# UI
# -----------------------------

st.title("🤟 ISL Gesture Translator - Flexible Mode")
st.markdown("**Supports 1 or 2 hands detection**")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Camera Feed")
    video_placeholder = st.empty()

with col2:
    st.subheader("📊 Prediction Info")
    gesture_text = st.empty()
    confidence_text = st.empty()
    hands_detected_text = st.empty()
    
    st.subheader("💬 Sentence Builder")
    sentence_display = st.empty()
    
    if st.button("🗑️ Clear Sentence"):
        st.session_state.sentence = []
        st.rerun()
    
    if st.button("🔊 Speak Sentence"):
        if st.session_state.sentence:
            full_sentence = " ".join(st.session_state.sentence)
            speak(full_sentence)
            st.success(f"Speaking: {full_sentence}")

# -----------------------------
# Video capture
# -----------------------------

cap = cv2.VideoCapture(0)

# -----------------------------
# Main loop
# -----------------------------

while cap.isOpened():
    
    ret, frame = cap.read()
    
    if not ret:
        st.error("Failed to access camera")
        break
    
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(frame_rgb)
    
    current_gesture = None
    confidence = 0.0
    num_hands = 0
    
    if results.multi_hand_landmarks:
        
        num_hands = len(results.multi_hand_landmarks)
        
        # Extract features for all detected hands
        all_features = []
        
        for hand_landmarks in results.multi_hand_landmarks:
            
            # Draw landmarks
            mp_draw.draw_landmarks(
                frame_rgb,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            
            wrist = hand_landmarks.landmark[0]
            
            hand_features = []
            
            # Extract 63 features per hand
            for lm in hand_landmarks.landmark:
                hand_features.append(lm.x - wrist.x)
                hand_features.append(lm.y - wrist.y)
                hand_features.append(lm.z)
            
            all_features.extend(hand_features)
        
        # Flexible padding: pad to 126 features
        if num_hands == 1:
            all_features.extend([0.0] * 63)  # Pad second hand with zeros
        
        # Ensure exactly 126 features
        if len(all_features) == 126:
            
            # Scale and predict
            features_scaled = scaler.transform([all_features])
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            confidence = max(probabilities)
            
            # Add to buffer for stability
            st.session_state.prediction_buffer.append(prediction)
            
            # Use most common prediction in buffer
            if len(st.session_state.prediction_buffer) >= 5:
                from collections import Counter
                most_common = Counter(st.session_state.prediction_buffer).most_common(1)[0][0]
                current_gesture = most_common
            else:
                current_gesture = prediction
            
            # Add to sentence if stable and confident
            current_time = time.time()
            
            if (current_gesture != st.session_state.last_gesture and 
                confidence > 0.85 and
                current_time - st.session_state.last_time > 2.0):
                
                st.session_state.sentence.append(current_gesture)
                st.session_state.last_gesture = current_gesture
                st.session_state.last_time = current_time
                speak(current_gesture)
    
    # Display info
    if current_gesture:
        gesture_text.markdown(f"### 🤟 **{current_gesture}**")
        confidence_text.markdown(f"**Confidence:** {confidence*100:.1f}%")
        hands_detected_text.markdown(f"**Hands Detected:** {num_hands}")
    else:
        gesture_text.markdown("### 👋 Show a gesture")
        confidence_text.markdown("**Confidence:** --")
        hands_detected_text.markdown("**Hands Detected:** 0")
    
    # Display sentence
    if st.session_state.sentence:
        sentence_display.markdown(f"### 💬 {' '.join(st.session_state.sentence)}")
    else:
        sentence_display.markdown("### 💬 *No gestures yet*")
    
    # Display frame
    video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
    
    # Check for stop
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()

# Made with Bob
