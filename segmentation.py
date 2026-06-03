"""
Unified Video Segmentation Module
Supports both Frame Difference and MOG2 methods with selectable algorithm.
Default: MOG2
"""

import cv2
import numpy as np
from scipy.signal import find_peaks


class VideoSegmenter:
    """
    Unified video segmenter supporting multiple algorithms.
    
    Algorithms:
    - 'mog2': MOG2 background subtraction (default, more robust)
    - 'frame_diff': Frame difference (faster, simpler)
    """
    
    def __init__(self, expected_segments=None, valley_prominence=0.2, min_segment_duration=0.5,
                 algorithm='mog2', history=500, var_threshold=16, detect_shadows=False):
        """
        Initialize the video segmenter.
        
        Args:
            expected_segments: Expected number of segments (None = auto-detect all significant segments)
            valley_prominence: Valley prominence for peak detection (0-1)
            min_segment_duration: Minimum segment duration in seconds
            algorithm: 'mog2' (default) or 'frame_diff'
            history: MOG2 history parameter (only for MOG2)
            var_threshold: MOG2 variance threshold (only for MOG2)
            detect_shadows: Whether to detect shadows (only for MOG2)
        """
        self.expected_segments = expected_segments  # None = auto-detect
        self.valley_prominence = valley_prominence
        self.min_segment_duration = min_segment_duration
        self.algorithm = algorithm.lower()
        
        # MOG2 specific parameters
        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows
        
        if self.algorithm not in ['mog2', 'frame_diff']:
            raise ValueError(f"Unknown algorithm: {algorithm}. Use 'mog2' or 'frame_diff'")
    
    def calculate_motion_profile(self, video_path):
        """
        Calculate motion profile using selected algorithm.
        
        Args:
            video_path: Path to video file
            
        Returns:
            tuple: (motion_scores, fps, frames_list)
        """
        if self.algorithm == 'mog2':
            return self._calculate_motion_mog2(video_path)
        else:
            return self._calculate_motion_frame_diff(video_path)
    
    def _calculate_motion_mog2(self, video_path):
        """Calculate motion using MOG2 background subtraction."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Create MOG2 background subtractor
        mog = cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=self.detect_shadows
        )
        
        motion_scores = []
        frames_list = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frames_list.append(frame)
            
            # Apply MOG2 to get foreground mask
            fg_mask = mog.apply(frame)
            
            # Calculate motion score (percentage of foreground pixels)
            if self.detect_shadows:
                motion_pixels = np.sum(fg_mask == 255)
            else:
                motion_pixels = np.sum(fg_mask > 0)
            
            total_pixels = fg_mask.shape[0] * fg_mask.shape[1]
            motion_score = motion_pixels / total_pixels
            
            motion_scores.append(motion_score)
        
        cap.release()
        
        return np.array(motion_scores), fps, frames_list
    
    def _calculate_motion_frame_diff(self, video_path):
        """Calculate motion using frame difference."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        motion_scores = []
        prev_frame = None
        frames_list = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frames_list.append(frame)
            
            # Convert to grayscale and blur
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            
            if prev_frame is not None:
                # Calculate frame difference
                frame_delta = cv2.absdiff(prev_frame, gray)
                
                # Calculate motion score
                motion_score = np.sum(frame_delta) / (gray.shape[0] * gray.shape[1])
                motion_scores.append(motion_score)
            else:
                motion_scores.append(0)
            
            prev_frame = gray
        
        cap.release()
        
        return np.array(motion_scores), fps, frames_list
    
    def smooth_motion_profile(self, motion_scores, window_size=15):
        """Smooth motion profile using moving average."""
        kernel = np.ones(window_size) / window_size
        smoothed = np.convolve(motion_scores, kernel, mode='same')
        return smoothed
    
    def find_segment_boundaries(self, motion_scores, fps):
        """
        Find segment boundaries by detecting motion valleys.
        
        Args:
            motion_scores: Array of motion scores
            fps: Frames per second
            
        Returns:
            List of (start_frame, end_frame) tuples
        """
        # Smooth the motion profile
        window_size = int(fps * 0.3)
        smoothed = self.smooth_motion_profile(motion_scores, window_size)
        
        # Normalize to 0-1 range
        if np.max(smoothed) > 0:
            normalized = smoothed / np.max(smoothed)
        else:
            normalized = smoothed
        
        # Invert to find valleys
        inverted = 1 - normalized
        
        # Find peaks in inverted signal
        min_distance = int(fps * self.min_segment_duration)
        
        peaks, properties = find_peaks(
            inverted,
            prominence=self.valley_prominence,
            distance=min_distance
        )
        
        # Auto-detect mode: use all significant peaks
        if self.expected_segments is None:
            # Use all detected peaks (they're already filtered by prominence)
            selected_peaks = sorted(peaks)
        else:
            # Fixed mode: select top N-1 peaks for N segments
            if len(peaks) > 0:
                prominences = properties['prominences']
                sorted_indices = np.argsort(prominences)[::-1]
                num_valleys = self.expected_segments - 1
                selected_peaks = sorted(peaks[sorted_indices[:num_valleys]])
            else:
                selected_peaks = []
        
        # Create segments
        segments = []
        start = 0
        
        for valley_idx in selected_peaks:
            segments.append((start, valley_idx))
            start = valley_idx + 1
        
        segments.append((start, len(motion_scores) - 1))
        
        return segments
    
    def process(self, frame):
        """
        Process a single frame for real-time streaming (webcam mode).
        Uses simple motion detection for real-time performance.
        
        Args:
            frame: Current video frame
            
        Returns:
            tuple: (state, segment)
                state: "IDLE", "RECORDING", or "FINISHED"
                segment: List of frames if FINISHED, else None
        """
        # Initialize state variables if not exists
        if not hasattr(self, 'prev_frame_rt'):
            self.prev_frame_rt = None
            self.state_rt = "IDLE"
            self.frames_buffer_rt = []
            self.active_counter_rt = 0
            self.idle_counter_rt = 0
            self.min_active_frames_rt = 5
            self.min_idle_frames_rt = 10
            self.motion_threshold_rt = 15.0
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame_rt is None:
            self.prev_frame_rt = gray
            return "IDLE", None

        # Compute frame difference
        frame_delta = cv2.absdiff(self.prev_frame_rt, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Calculate motion score
        motion_score = np.sum(thresh) / 255.0
        
        # Update previous frame
        self.prev_frame_rt = gray

        # Check if moving
        is_moving = motion_score > self.motion_threshold_rt * 100

        if is_moving:
            self.idle_counter_rt = 0
            self.active_counter_rt += 1
        else:
            self.idle_counter_rt += 1

        # State Machine
        if self.state_rt == "IDLE":
            if self.active_counter_rt >= self.min_active_frames_rt:
                self.state_rt = "RECORDING"
                self.frames_buffer_rt = []
        
        elif self.state_rt == "RECORDING":
            self.frames_buffer_rt.append(frame)
            
            if self.idle_counter_rt >= self.min_idle_frames_rt:
                self.state_rt = "IDLE"
                self.active_counter_rt = 0
                
                # Return the captured segment
                segment = list(self.frames_buffer_rt)
                self.frames_buffer_rt = []
                return "FINISHED", segment

        return self.state_rt, None
    
    def segment_video(self, video_path):
        """
        Segment video and return segment information.
        
        Args:
            video_path: Path to video file
            
        Returns:
            tuple: (segment_info, motion_scores, fps, frames_list)
        """
        # Calculate motion profile using selected algorithm
        motion_scores, fps, frames_list = self.calculate_motion_profile(video_path)
        
        # Find segment boundaries
        segments = self.find_segment_boundaries(motion_scores, fps)
        
        # Create segment info
        segment_info = []
        for i, (start, end) in enumerate(segments):
            duration = (end - start) / fps
            segment_info.append({
                'segment_num': i + 1,
                'start_frame': start,
                'end_frame': end,
                'num_frames': end - start,
                'duration': duration,
                'start_time': start / fps,
                'end_time': end / fps
            })
        
        return segment_info, motion_scores, fps, frames_list


# Backward compatibility functions
def segment_video(video_path, expected_segments=None, algorithm='mog2'):
    """
    Convenience function to segment a video.
    
    Args:
        video_path: Path to video file
        expected_segments: Expected number of segments (None = auto-detect)
        algorithm: 'mog2' (default) or 'frame_diff'
        
    Returns:
        List of segment dictionaries
    """
    segmenter = VideoSegmenter(expected_segments=expected_segments, algorithm=algorithm)
    segment_info, _, _, _ = segmenter.segment_video(video_path)
    return segment_info


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        expected = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        algo = sys.argv[3] if len(sys.argv) > 3 else 'mog2'
        
        print(f"Segmenting: {video_path}")
        print(f"Expected segments: {expected}")
        print(f"Algorithm: {algo}")
        
        segments = segment_video(video_path, expected, algo)
        
        print(f"\nFound {len(segments)} segments:")
        for seg in segments:
            print(f"  Segment {seg['segment_num']}: "
                  f"{seg['start_time']:.2f}s - {seg['end_time']:.2f}s "
                  f"({seg['duration']:.2f}s, {seg['num_frames']} frames)")
    else:
        print("Usage: python segmentation.py <video_path> [expected_segments] [algorithm]")
        print("  algorithm: 'mog2' (default) or 'frame_diff'")
