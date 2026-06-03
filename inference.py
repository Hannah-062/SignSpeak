import timm
import torch.nn as nn
import torch
import cv2
import json
import torchvision.transforms as T
import argparse
import os
from llm import correct_sentence_with_llm
from tts import speak_text

# Define the Model Class (Same as in Notebook)
class GlossModel(nn.Module):
    def __init__(self, num_gloss):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=True
        )
        self.backbone.reset_classifier(0)

        # FREEZE BACKBONE
        for param in self.backbone.parameters():
            param.requires_grad = False

        feat_dim = self.backbone.num_features

        # Temporal Modeling
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=4, batch_first=True
        )

        # Regularization
        self.dropout = nn.Dropout(0.5)

        # Classifier
        self.classifier = nn.Linear(feat_dim, num_gloss + 1)

    def forward(self, x):
        B,T,C,H,W = x.shape
        x = x.reshape(B*T, C, H, W)

        feats = self.backbone(x)
        feats = feats.reshape(B, T, -1)

        # Attention over time
        feats, _ = self.temporal_attn(feats, feats, feats)

        feats = feats.mean(1)  # aggregate time
        feats = self.dropout(feats)

        return self.classifier(feats)

def load_video_for_inference(video_path, transform, max_frames=64, bbox=None):
    """
    video_path: path to video file
    transform: torchvision transform
    max_frames: number of frames expected by model
    bbox: optional (x1, y1, x2, y2)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    while len(frames) < max_frames and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Optional crop
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            frame = frame[y1:y2, x1:x2]

        # OpenCV BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Apply transform
        frame = transform(frame)

        frames.append(frame)

    cap.release()

    # Handle short videos (repeat last frame)
    if len(frames) == 0:
        raise RuntimeError("No frames read from video")

    while len(frames) < max_frames:
        frames.append(frames[-1])

    # Shape: (1, T, C, H, W)
    video_tensor = torch.stack(frames).unsqueeze(0)

    return video_tensor

from collections import deque

class RealTimeInference:
    def __init__(self, model, idx_to_word, device, transform, buffer_size=64):
        self.model = model
        self.idx_to_word = idx_to_word
        self.device = device
        self.transform = transform
        self.buffer_size = buffer_size
        self.buffer = deque(maxlen=buffer_size)
        self.current_prediction = "Waiting..."

    def process_frame(self, frame):
        # Preprocess frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        transformed_frame = self.transform(rgb_frame)
        self.buffer.append(transformed_frame)

        # Run inference if buffer is full (or partial if you want)
        if len(self.buffer) == self.buffer_size:
            # Prepare tensor: (1, T, C, H, W)
            video_tensor = torch.stack(list(self.buffer)).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                logits = self.model(video_tensor)
                pred_idx = logits.argmax(dim=-1).item()
                self.current_prediction = self.idx_to_word.get(str(pred_idx), "<UNK>")
        
        return self.current_prediction

def main():
    parser = argparse.ArgumentParser(description="WASL Inference Script")
    parser.add_argument("--input", type=str, required=True, help="Path to input video or webcam index (e.g., 0)")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to output video (only for non-stream mode)")
    parser.add_argument("--model_path", type=str, default="model_wlasl.pth", help="Path to model weights")
    parser.add_argument("--vocab_path", type=str, default="vocab.json", help="Path to vocab json")
    parser.add_argument("--stream", action="store_true", help="Enable real-time streaming mode")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Vocab
    with open(args.vocab_path, "r") as file:
        data = json.load(file)
    idx_to_word = data["idx_to_word"]
    num_gloss = len(idx_to_word)

    # Load Model
    print("Loading model...")
    model = GlossModel(num_gloss=num_gloss)
    state_dict = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("Model loaded.")

    # Define Transforms
    inference_tf = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Handle Input Source
    input_source = args.input
    if input_source.isdigit():
        input_source = int(input_source)

    cap = cv2.VideoCapture(input_source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {input_source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if args.stream:
        print("Starting streaming mode. Press 'q' to exit.")
        
        # Import Segmenter
        from segmentation import VideoSegmenter
        prediction_history = []

        segmenter = VideoSegmenter(motion_threshold=5.0, min_active_frames=3, min_idle_frames=10)
        
        current_pred = "Waiting for motion..."
        state_text = "IDLE"


        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process Frame through Segmenter
            state, segment = segmenter.process(frame)
            
            if state == "RECORDING":
                state_text = "REC (Moving)"
                color = (0, 0, 255) # Red
            elif state == "IDLE":
                state_text = "IDLE"
                color = (255, 0, 0) # Blue
            
            # If a segment is finished, run inference
            if state == "FINISHED" and segment is not None:
                print("Processing segment...")
                state_text = "PROCESSING"
                
                # Preprocess segment
                # We need to turn list of frames into tensor
                # Reuse load_video logic but from list
                try:
                    # 1. Resize/Transform
                    processed_frames = []
                    for f in segment:
                        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                        f_t = inference_tf(f_rgb)
                        processed_frames.append(f_t)
                    
                    # 2. Handle length (pad or cut)
                    # Model expects ~64 frames. 
                    if len(processed_frames) == 0:
                        continue
                        
                    while len(processed_frames) < 64:
                        processed_frames.append(processed_frames[-1])
                    
                    # 3. Stack
                    video_tensor = torch.stack(processed_frames).unsqueeze(0).to(device)
                    
                    # 4. Inference
                    with torch.no_grad():
                        logits = model(video_tensor)
                        probs = torch.softmax(logits, dim=-1)
                        pred_idx = probs.argmax(dim=-1).item()
                        max_prob = probs[0, pred_idx].item()
                        current_pred = idx_to_word.get(str(pred_idx), "<UNK>")
                        prediction_history.append((current_pred, max_prob))
                        
                        print(f"\n>>> IDENTIFIED: {current_pred} (Confidence: {max_prob:.2%})\n")
                        
                        # Save Segment
                        filename = args.input.split("/")[-1].split(".")[0]
                        output_dir = f"segmented_outputs/{filename}"
                        os.makedirs(output_dir, exist_ok=True)
                        
                        # Use a timestamp or counter for unique filenames
                        import time
                        timestamp = int(time.time())
                        segment_filename = os.path.join(output_dir, f"segment_{timestamp}_{current_pred}.mp4")
                        
                        # Save frames
                        if len(segment) > 0:
                            h, w, _ = segment[0].shape
                            # Use same FPS as input or default to 30
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            seg_out = cv2.VideoWriter(segment_filename, fourcc, fps, (w, h))
                            for f in segment:
                                seg_out.write(f)
                            seg_out.release()
                            print(f"Saved segment to {segment_filename}")
                        
                except Exception as e:
                    print(f"Inference error: {e}")

            # Visualization
            cv2.rectangle(frame, (0, height-40), (width, height), (0, 0, 0), -1)
            
            # Status Indicator (Circle)
            cv2.circle(frame, (30, 30), 10, color, -1)
            cv2.putText(frame, state_text, (50, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Prediction Text
            cv2.putText(frame, f"Pred: {current_pred}", (10, height-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("WASL Inference (Segmented)", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

        print(f"Prediction History: {prediction_history}")
        if len(prediction_history) > 0:
            final_text = correct_sentence_with_llm(prediction_history)
            print(f">>> LLM CORRECTED OUTPUT: {final_text}")

            speak_text(final_text)
            prediction_history.clear()

    else:
        # Batch Mode (Original Logic)
        print(f"Processing video: {args.input}")
        try:
            video_tensor = load_video_for_inference(
                video_path=args.input,
                transform=inference_tf,
                max_frames=64
            ).to(device)
        except Exception as e:
            print(f"Error loading video: {e}")
            return

        with torch.no_grad():
            logits = model(video_tensor)
            pred_idx = logits.argmax(dim=-1).item()
            pred_word = idx_to_word.get(str(pred_idx), "<UNK>")

        print(f"Prediction: {pred_word}")

        # Create Output Video with Overlay
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

        # Reset cap for writing
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            text = f"Prediction: {pred_word}"
            cv2.rectangle(frame, (5, height - 30), (300, height), (0, 0, 0), -1)
            cv2.putText(frame, text, (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            out.write(frame)

        cap.release()
        out.release()
        print(f"Output video saved to {args.output}")

if __name__ == "__main__":
    main()
