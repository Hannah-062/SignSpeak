
import streamlit as st
import cv2
import torch
import torch.nn as nn
import timm
import os
import time
import json
import tempfile
import torchvision.transforms as T
import torchvision.transforms as T
from PIL import Image
import requests
import urllib.parse
from twilio.rest import Client

# Import existing modules
# We assume inference.py, tts.py, segmentation.py are in the same directory
from inference import GlossModel, load_video_for_inference
from tts import speak_text
from segmentation import VideoSegmenter
from llm import correct_sentence_with_llm

# --- Configuration ---
MODELS = {
    "WLASL (Default)": {
        "model": "model_wlasl.pth",
        "vocab": "vocab.json",
        "description": "Standard WLASL model"
    },
    "Custom Model 11": {
        "model": "custom_model_11.pth",
        "vocab": "vocab_custom.json",
        "description": "Custom trained model variant 11"
    },
    "Gloss Model Final": {
        "model": "gloss_model_final_31012026.pth",
        "vocab": "vocab_gloss_model.json",
        "description": "Final Gloss Model (31 Jan 2026)"
    }
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Utils ---
@st.cache_resource
def load_resources(model_path, vocab_path):
    """Loads model and vocab once and caches them."""
    st.write(f"Using device: {DEVICE}")
    st.write(f"Loading model: {os.path.basename(model_path)}")
    
    # Load Vocab
    if not os.path.exists(vocab_path):
        st.error(f"Vocab file not found: {vocab_path}")
        return None, None, None

    with open(vocab_path, "r") as file:
        data = json.load(file)
    idx_to_word = data["idx_to_word"]
    num_gloss = len(idx_to_word)

    # Load Model
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
        return None, None, None

    model = GlossModel(num_gloss=num_gloss)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    # Handle checkpoint dictionary vs pure state_dict
    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    
    # Transform
    inference_tf = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return model, idx_to_word, inference_tf

def get_location():
    """Fetches approximate location via IP."""
    try:
        response = requests.get('https://ipinfo.io/json')
        data = response.json()
        loc = data.get('loc', '')
        if loc:
            lat, lon = loc.split(',')
            return f"https://www.google.com/maps?q={lat},{lon}"
    except Exception as e:
        return None
    return None

def send_sms_twilio(to_number, message, account_sid, auth_token, from_number):
    """Sends SMS using Twilio."""
    try:
        client = Client(account_sid, auth_token)
        message = client.messages.create(
            body=message,
            from_=from_number,
            to=to_number
        )
        return True, message.sid
    except Exception as e:
        return False, str(e)

# --- UI Sections ---

def render_quick_phrases():
    st.header("🗣️ Quick Phrases")
    st.markdown("Click a button to speak the phrase.")

    phrases = ["Hello", "Thank You", "Yes", "No", "I need help", "Water Please"]
    
    cols = st.columns(3)
    for i, phrase in enumerate(phrases):
        with cols[i % 3]:
            if st.button(phrase, use_container_width=True):
                audio_path = speak_text(phrase)
                if audio_path:
                    st.audio(audio_path, format="audio/mp3", autoplay=True)
    
    st.markdown("---")
    st.markdown("---")
    # SOS Button
    if st.button("🚨 SOS - EMERGENCY 🚨", type="primary", use_container_width=True):
        # 1. Speak
        audio_path = speak_text("SOS! I need emergency help immediately!")
        if audio_path:
            st.audio(audio_path, format="audio/mp3", autoplay=True)
            
        # 2. Get Location & Prepare SMS
        emergency_number = st.session_state.get('emergency_contact', '')
        
        if not emergency_number:
            st.error("⚠️ Please set an Emergency Number in the Sidebar Configuration first!")
        else:
            with st.spinner("Fetching location..."):
                location_link = get_location()
                
            if location_link:
                message = f"SOS! I need help! My Location: {location_link}"
            else:
                message = "SOS! I need help! (Location fetch failed)"
                
            # Encode for URL
            encoded_message = urllib.parse.quote(message)
            sms_link = f"sms:{emergency_number}?&body={encoded_message}"
            
            # Auto-Send Logic (Twilio)
            twilio_sid = st.session_state.get('twilio_sid', '')
            twilio_token = st.session_state.get('twilio_token', '')
            twilio_from = st.session_state.get('twilio_from', '')
            
            sent_auto = False
            if twilio_sid and twilio_token and twilio_from:
                with st.spinner("Attempting to auto-send SMS..."):
                    success, response = send_sms_twilio(emergency_number, message, twilio_sid, twilio_token, twilio_from)
                    if success:
                        st.success(f"✅ SMS sent successfully! (SID: {response})")
                        sent_auto = True
                    else:
                        st.error(f"❌ Auto-send failed: {response}")
            
            if not sent_auto:
                # Fallback to manual link
                st.warning(f"**Sending to {emergency_number}:**\n\n{message}")
                
                # Display Big Link
                st.markdown(f"""
                <a href="{sms_link}" style="
                    display: block;
                    width: 100%;
                    background-color: #ff4b4b;
                    color: white;
                    text-align: center;
                    padding: 15px;
                    text-decoration: none;
                    font-weight: bold;
                    border-radius: 8px;
                    font-size: 20px;
                    margin-top: 10px;
                ">📲 CLICK TO SEND SMS</a>
                """, unsafe_allow_html=True)

def render_video_upload(model, idx_to_word, transform, target_language="English", lang_code="en"):
    st.header(f"📂 Video Upload Inference ({target_language})")
    uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi"])

    if uploaded_file is not None:
        # Save to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") 
        tfile.write(uploaded_file.read())
        tfile.close()
        video_path = tfile.name
        
        st.video(video_path)
        
        if st.button("Analyze Video", type="primary"):
            with st.spinner("Segmenting and analyzing video..."):
                try:
                    # Get segmentation settings from session state
                    seg_algo = st.session_state.get('seg_algorithm', 'mog2')
                    prominence = st.session_state.get('prominence', 0.25)
                    
                    # Segment the video
                    st.info(f"🔍 Using {seg_algo.upper()} algorithm with prominence={prominence}")
                    
                    segmenter = VideoSegmenter(
                        expected_segments=None,  # Auto-detect
                        algorithm=seg_algo,
                        valley_prominence=prominence,
                        min_segment_duration=0.5
                    )
                    
                    segment_info, _, fps, frames_list = segmenter.segment_video(video_path)
                    
                    st.success(f"✅ Detected **{len(segment_info)}** segments")
                    
                    # Process each segment
                    results = []
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, seg in enumerate(segment_info):
                        status_text.text(f"Analyzing segment {i+1}/{len(segment_info)}...")
                        
                        # Extract frames for this segment
                        start_frame = seg['start_frame']
                        end_frame = seg['end_frame']
                        segment_frames = frames_list[start_frame:end_frame+1]
                        
                        # Process frames
                        processed_frames = []
                        for frame in segment_frames:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            frame_t = transform(frame_rgb)
                            processed_frames.append(frame_t)
                        
                        # Pad/truncate to 64 frames
                        if len(processed_frames) < 64:
                            while len(processed_frames) < 64:
                                processed_frames.append(processed_frames[-1])
                        else:
                            processed_frames = processed_frames[:64]
                        
                        # Run inference
                        video_tensor = torch.stack(processed_frames).unsqueeze(0).to(DEVICE)
                        
                        with torch.no_grad():
                            logits = model(video_tensor)
                            probs = torch.softmax(logits, dim=-1)
                            pred_idx = logits.argmax(dim=-1).item()
                            confidence = probs[0, pred_idx].item()
                            pred_word = idx_to_word.get(str(pred_idx), "<UNK>")
                        
                        results.append({
                            'segment': i + 1,
                            'word': pred_word,
                            'confidence': confidence,
                            'duration': seg['duration'],
                            'start_time': seg['start_time'],
                            'end_time': seg['end_time']
                        })
                        
                        progress_bar.progress((i + 1) / len(segment_info))
                    
                    status_text.empty()
                    progress_bar.empty()
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Analysis Results")
                    
                    # Create sentence
                    raw_sentence = " ".join([r['word'] for r in results])
                    st.markdown(f"### 📝 Raw Detected Phrase:")
                    st.markdown(f"**{raw_sentence}**")
                    
                    # LLM Correction
                    with st.spinner("🤖 AI is refining and translating..."):
                        word_conf_list = [(r['word'], r['confidence']) for r in results]
                        llm_response = correct_sentence_with_llm(word_conf_list)
                        
                        # Handle potential fallback (raw string) vs JSON dict
                        if isinstance(llm_response, dict):
                            # It's our new JSON format
                            corrected_sentence = llm_response.get(lang_code.lower(), "")
                            # Fallback if key missing (e.g. 'ml' vs 'malayalam' mismatch in prompt return)
                            if not corrected_sentence:
                                # Try full name keys
                                key_map = {"en": "english", "hi": "hindi", "ml": "malayalam"}
                                corrected_sentence = llm_response.get(key_map.get(lang_code, "english"), "")
                        else:
                            # Old string format (fallback)
                            corrected_sentence = str(llm_response)
                    
                    st.markdown(f"### ✨ AI Corrected Phrase ({target_language}):")
                    st.markdown(f"## **{corrected_sentence}**")
                    
                    # Auto-play Audio
                    if corrected_sentence:
                        audio_path = speak_text(corrected_sentence, lang=lang_code)
                        if audio_path:
                            st.audio(audio_path, format="audio/mp3", autoplay=True)
                    
                    st.markdown("---")
                    
                    # Detailed results table
                    st.markdown("### 📋 Segment Details:")
                    
                    for idx, result in enumerate(results):
                        # Create expandable section for each segment
                        with st.expander(f"🎬 Segment #{result['segment']}: **{result['word']}** ({result['confidence']:.1%})", expanded=True):
                            col1, col2, col3, col4 = st.columns([1, 2, 2, 2])
                            
                            with col1:
                                st.metric("Segment", f"#{result['segment']}")
                            
                            with col2:
                                st.metric("Word", result['word'])
                            
                            with col3:
                                confidence_color = "🟢" if result['confidence'] > 0.7 else "🟡" if result['confidence'] > 0.4 else "🔴"
                                st.metric("Confidence", f"{confidence_color} {result['confidence']:.1%}")
                            
                            with col4:
                                st.metric("Duration", f"{result['duration']:.2f}s")
                            
                            st.caption(f"⏱️ Time: {result['start_time']:.2f}s - {result['end_time']:.2f}s")
                            
                            # Create and display segment video
                            try:
                                seg_info = segment_info[idx]
                                start_frame = seg_info['start_frame']
                                end_frame = seg_info['end_frame']
                                segment_frames = frames_list[start_frame:end_frame+1]
                                
                                # Create temporary video file for this segment
                                temp_seg_file = tempfile.NamedTemporaryFile(delete=False, suffix=f"_seg_{result['segment']}.mp4")
                                temp_seg_path = temp_seg_file.name
                                temp_seg_file.close()
                                
                                # Write segment video
                                if len(segment_frames) > 0:
                                    height, width = segment_frames[0].shape[:2]
                                    fourcc = cv2.VideoWriter_fourcc(*'avc1')
                                    out = cv2.VideoWriter(temp_seg_path, fourcc, fps, (width, height))
                                    
                                    for frame in segment_frames:
                                        out.write(frame)
                                    
                                    out.release()
                                    
                                    # Display the segment video
                                    st.video(temp_seg_path)
                                    
                                    # Add download button
                                    with open(temp_seg_path, 'rb') as f:
                                        st.download_button(
                                            label=f"⬇️ Download Segment #{result['segment']}",
                                            data=f,
                                            file_name=f"segment_{result['segment']}_{result['word']}.mp4",
                                            mime="video/mp4"
                                        )
                                
                            except Exception as e:
                                st.warning(f"Could not create video preview: {e}")
                    
                    st.markdown("---")
                    
                    # TTS option (Replay)
                    if st.button("🔊 Replay phrase"):
                        audio_path = speak_text(corrected_sentence, lang=lang_code)
                        if audio_path:
                            st.audio(audio_path, format="audio/mp3", autoplay=True)
                    
                except Exception as e:
                    st.error(f"Error processing video: {e}")
                    import traceback
                    st.code(traceback.format_exc())
                finally:
                    # Clean up temp file
                    pass



def render_single_video_test(model, idx_to_word, transform):
    st.header("🧪 Single Video Test")
    st.markdown("Upload a short video of a single sign to test the model's prediction directly.")
    
    uploaded_file = st.file_uploader("Upload a video clip", type=["mp4", "mov", "avi", "webm"], key="single_test")
    
    if uploaded_file is not None:
        # Save to temp
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".webm")
        tfile.write(uploaded_file.read())
        tfile.close()
        video_path = tfile.name
        
        st.video(video_path)
        
        if st.button("Run Inference", type="primary"):
            with st.spinner("Analyzing video..."):
                try:
                    # Process Video
                    cap = cv2.VideoCapture(video_path)
                    frames = []
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frames.append(frame)
                    cap.release()
                    
                    if len(frames) == 0:
                        st.error("Could not read frames from video.")
                        return

                    # Preprocess
                    processed_frames = []
                    for frame in frames:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_t = transform(frame_rgb)
                        processed_frames.append(frame_t)
                    
                    # Pad/Truncate
                    if len(processed_frames) < 64:
                        while len(processed_frames) < 64:
                            processed_frames.append(processed_frames[-1])
                    else:
                        processed_frames = processed_frames[:64]
                        
                    # Inference
                    video_tensor = torch.stack(processed_frames).unsqueeze(0).to(DEVICE)
                    
                    with torch.no_grad():
                        logits = model(video_tensor)
                        probs = torch.softmax(logits, dim=-1)
                        
                        # Top 5
                        top5_prob, top5_idx = torch.topk(probs, 5)
                        
                    # Display Results
                    st.subheader("Results")
                    
                    # Top 1
                    top_pred_idx = top5_idx[0][0].item()
                    top_pred_word = idx_to_word.get(str(top_pred_idx), "<UNK>")
                    top_prob = top5_prob[0][0].item()
                    
                    st.success(f"**Top Prediction:** {top_pred_word} ({top_prob:.2%})")
                    
                    # Chart
                    st.markdown("### Top 5 Predictions")
                    
                    results = []
                    for i in range(5):
                        idx = top5_idx[0][i].item()
                        prob = top5_prob[0][i].item()
                        word = idx_to_word.get(str(idx), "<UNK>")
                        results.append({"Word": word, "Confidence": f"{prob:.2%}"})
                    
                    st.table(results)
                    
                except Exception as e:
                    st.error(f"Error during inference: {e}")
                    st.write(e)

def render_webcam(model, idx_to_word, transform):
    st.header("📹 Real-time Webcam Inference")
    st.markdown("Uses your local webcam. Press **Start** to begin streaming.")
    
    run = st.checkbox('Start Webcam')
    frame_placeholder = st.empty()
    status_text = st.empty()
    prediction_text = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("Could not open webcam.")
            return

        # Initialize Segmenter with selected algorithm and auto-detection
        seg_algo = st.session_state.get('seg_algorithm', 'mog2')
        prominence = st.session_state.get('prominence', 0.25)
        
        segmenter = VideoSegmenter(
            expected_segments=None,  # Auto-detect
            algorithm=seg_algo,
            valley_prominence=prominence,
            min_segment_duration=0.5
        )
        curr_pred = "Waiting..."
        
        # We need a buffer for the processing logic similar to inference.py
        # Actually inference.py's stream logic handles accumulation in segmenter process?
        # No, segmenter returns a segment. We need to process that segment.
        
        try:
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to capture frame")
                    break
                
                # --- Logic from inference.py stream mode ---
                state, segment = segmenter.process(frame)
                
                # Visuals
                display_frame = frame.copy()
                
                # Status
                if state == "RECORDING":
                    status_text.markdown("🔴 **Recording (Motion Detected)**")
                    cv2.circle(display_frame, (30, 30), 10, (0, 0, 255), -1)
                elif state == "IDLE":
                    status_text.markdown("🔵 **Idle (Waiting for motion)**")
                    cv2.circle(display_frame, (30, 30), 10, (255, 0, 0), -1)
                
                # Inference Trigger
                if state == "FINISHED" and segment is not None:
                    status_text.markdown("⚙️ **Processing Segment...**")
                    
                    # Process the segment
                    processed_frames = []
                    for f in segment:
                        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                        f_t = transform(f_rgb)
                        processed_frames.append(f_t)
                    
                    if len(processed_frames) > 0:
                        # Pad/Cut
                        while len(processed_frames) < 64:
                            processed_frames.append(processed_frames[-1])
                        
                        video_tensor = torch.stack(processed_frames).unsqueeze(0).to(DEVICE)
                        
                        with torch.no_grad():
                            logits = model(video_tensor)
                            probs = torch.softmax(logits, dim=-1)
                            pred_idx = probs.argmax(dim=-1).item()
                            max_prob = probs[0, pred_idx].item()
                            curr_pred = idx_to_word.get(str(pred_idx), "<UNK>")
                        
                        prediction_text.success(f"Identified: **{curr_pred}** ({max_prob:.2%})")
                        
                        # Ideally play TTS here too? User didn't explicitly ask for TTS on webcam but might be nice.
                        # We'll skip auto-TTS for now to avoid spam, or add a toggle.

                # Overlay prediction on frame
                cv2.rectangle(display_frame, (0, display_frame.shape[0]-40), (display_frame.shape[1], display_frame.shape[0]), (0, 0, 0), -1)
                cv2.putText(display_frame, f"Pred: {curr_pred}", (10, display_frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Display in Streamlit
                # Convert BGR to RGB
                display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(display_frame, channels="RGB")
                
                # Streamlit loop needs a tiny sleep or it hogs CPU? 
                # OpenCV read acts as a wait usually.
                
        finally:
            cap.release()
    else:
        st.write("Webcam stopped.")

# --- Main App ---
def main():
    st.set_page_config(page_title="Sign Language AI", layout="wide")
    st.title("🤟 AI Sign Language Assistant")
    
    # Sidebar - Model Selection
    st.sidebar.title("🔧 Configuration")
    
    selected_model_name = st.sidebar.selectbox(
        "Select Model",
        options=list(MODELS.keys()),
        index=0
    )
    
    model_config = MODELS[selected_model_name]
    st.sidebar.info(f"ℹ️ {model_config['description']}")
    
    # Emergency Contact Input
    st.sidebar.markdown("---")
    st.sidebar.subheader("🚨 Emergency Settings")
    emergency_contact = st.sidebar.text_input("Emergency Number", value="", placeholder="+1234567890")
    st.session_state['emergency_contact'] = emergency_contact
    
    with st.sidebar.expander("🔴 Twilio Settings (Auto SMS)"):
        twilio_sid = st.text_input("Account SID", type="password")
        twilio_token = st.text_input("Auth Token", type="password")
        twilio_from = st.text_input("From Number")
        
        st.session_state['twilio_sid'] = twilio_sid
        st.session_state['twilio_token'] = twilio_token
        st.session_state['twilio_from'] = twilio_from
    
    # Load Resources based on selection
    model, idx_to_word, transform = load_resources(model_config["model"], model_config["vocab"])
    
    if model is None:
        st.stop()
        
    # Segmentation Algorithm Selector
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Segmentation Settings")
    
    seg_algorithm = st.sidebar.selectbox(
        "Algorithm",
        options=["mog2", "frame_diff"],
        index=0,  # Default to MOG2
        help="MOG2: More robust, better for varying lighting. Frame Diff: Faster, simpler."
    )
    
    # Prominence slider for auto-detection
    prominence = st.sidebar.slider(
        "Valley Prominence",
        min_value=0.1,
        max_value=0.5,
        value=0.25,
        step=0.05,
        help="Higher = fewer segments (more selective). Lower = more segments (more sensitive)."
    )
    
    # Display algorithm info
    if seg_algorithm == "mog2":
        st.sidebar.info("🔬 **MOG2**: Background subtraction method, robust to lighting changes")
    else:
        st.sidebar.info("⚡ **Frame Diff**: Fast frame difference method")
    
    st.sidebar.caption(f"🎯 Auto-detecting segments with prominence={prominence}")
    
    # Store in session state for use in other functions
    st.session_state['seg_algorithm'] = seg_algorithm
    st.session_state['prominence'] = prominence

    # Language Selection
    st.sidebar.markdown("---")
    st.sidebar.subheader("🌐 Language Settings")
    target_language = st.sidebar.selectbox(
        "Output Language",
        options=["English", "Hindi", "Malayalam"],
        index=0
    )
    
    # Map to ISO codes
    lang_map = {
        "English": "en",
        "Hindi": "hi",
        "Malayalam": "ml"
    }
    lang_code = lang_map[target_language]

    
    # Create Tabs
    tab_home, tab_quick, tab_upload, tab_single, tab_webcam = st.tabs([
        "🏠 Home", 
        "🗣️ Quick Phrases", 
        "📂 Video Upload", 
        "🧪 Single Video Test", 
        "📹 Webcam"
    ])
    
    with tab_home:
        st.markdown("""
        ### Welcome!
        This application helps bridge the communication gap using AI-powered Sign Language Recognition.
        
        **Features:**
        - **🗣️ Quick Phrases**: Tap to speak common phrases instantly.
        - **📂 Video Upload**: Analyze pre-recorded sign language videos with automatic segmentation.
        - **🧪 Single Video Test**: Test model on short clips of individual signs.
        - **📹 Webcam**: Real-time sign language translation.
        """)
        st.image("https://media.istockphoto.com/id/1146494787/vector/sign-language-hands.jpg?s=612x612&w=0&k=20&c=6y9C-pI_WkI4A4iT6t3N-Xj9_k7v4Q8_x_Z2_x_Z2_w=", width=300)

    with tab_quick:
        render_quick_phrases()
        
    with tab_upload:
        render_video_upload(model, idx_to_word, transform, target_language, lang_code)
        
    with tab_single:
        render_single_video_test(model, idx_to_word, transform)
        
    with tab_webcam:
        render_webcam(model, idx_to_word, transform)

if __name__ == "__main__":
    main()
