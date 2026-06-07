import cv2
import numpy as np
import os
import random
import json
from collections import deque
import time
import mediapipe as mp

class PoseMemeGenerator:
    def __init__(self, meme_folder='meme_templates', cache_file='pose_cache.json'):
        self.meme_folder = meme_folder
        self.cache_file = cache_file
        self.image_exts = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')
        
        print("🎭 Initializing MediaPipe Pose & Hand Detection...")
        
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Pose categories (based on actions/gestures)
        self.poses = [
            'thinking',
            'pointing',
            'index_finger_up',
            'facepalm',
            'arms_crossed',
            'hands_up',
            'praying',
            'peace_sign',
            'thumbs_up',
            'fist',
            'salute',
            'shrug',
            'dab',
            'hands_on_chin',
            'mind_blown',
            'mouth_open',
            'eyes_closed',
            'neutral'
        ]
        
        # Initialize empty dictionary for ALL poses
        self.poses_to_memes = {}
        for pose in self.poses:
            self.poses_to_memes[pose] = []
        
        # State
        self.current_pose = 'neutral'
        self.current_meme = None
        self.meme_display_counter = 0
        self.meme_display_duration = 90
        self.pose_history = deque(maxlen=5)
        self.meme_fade_counter = 0
        self.meme_fade_duration = 15
        
        # Performance
        self.fps_history = deque(maxlen=30)
        
        # Load memes
        self.load_or_categorize_memes()
        
        print("✅ Ready!")
        
    def load_or_categorize_memes(self):
        """Load memes from cache or categorize new ones"""
        # Always ensure all poses exist
        for pose in self.poses:
            if pose not in self.poses_to_memes:
                self.poses_to_memes[pose] = []
        
        if os.path.exists(self.cache_file):
            print(f"📦 Loading cache from {self.cache_file}...")
            try:
                with open(self.cache_file, 'r') as f:
                    loaded_data = json.load(f)
                
                # Merge loaded data
                for pose, memes in loaded_data.items():
                    if pose in self.poses_to_memes:
                        self.poses_to_memes[pose] = memes
                
                total = sum(len(memes) for memes in self.poses_to_memes.values())
                print(f"✅ Loaded {total} memes from cache")
                self.print_meme_summary()
                return
            except Exception as e:
                print(f"⚠️ Error loading cache: {e}")
                print("🔄 Will re-categorize memes...")
        
        self.categorize_memes_auto()
    
    def categorize_memes_auto(self):
        """Auto-categorize memes by filename"""
        # Ensure all poses exist before categorizing
        for pose in self.poses:
            if pose not in self.poses_to_memes:
                self.poses_to_memes[pose] = []
        
        if not os.path.exists(self.meme_folder):
            print(f"📁 Creating folder: {self.meme_folder}")
            os.makedirs(self.meme_folder)
            print(f"⚠️ Add meme images to '{self.meme_folder}' folder!")
            print("\n💡 NAME EXAMPLES:")
            print("   thinking_monkey.jpg")
            print("   facepalm_picard.jpg")
            print("   hands_on_chin_rage.jpg")
            print("   mind_blown_surprised.jpg")
            return
        
        files = [f for f in os.listdir(self.meme_folder) 
                if f.lower().endswith(self.image_exts)]
        
        if not files:
            print(f"⚠️ No images in '{self.meme_folder}'!")
            return
        
        print(f"\n🎨 Found {len(files)} meme templates")
        print("📋 Auto-categorizing by filename...\n")
        
        # Clear existing assignments for fresh categorization
        for pose in self.poses:
            self.poses_to_memes[pose] = []
        
        for filename in files:
            img_path = os.path.join(self.meme_folder, filename)
            pose = self.guess_pose_from_filename(filename)
            self.poses_to_memes[pose].append(img_path)
            print(f"✅ {filename} → {pose}")
        
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.poses_to_memes, f, indent=2)
            print(f"\n💾 Saved cache to {self.cache_file}")
        except Exception as e:
            print(f"⚠️ Could not save cache: {e}")
        
        self.print_meme_summary()
    
    def guess_pose_from_filename(self, filename):
        """Guess pose from filename"""
        filename_lower = filename.lower()
        
        pose_keywords = {
            'thinking': ['thinking', 'think', 'hmm', 'confused'],
            'pointing': ['pointing', 'point', 'finger'],
            'facepalm': ['facepalm', 'palm', 'disappointed'],
            'arms_crossed': ['crossed', 'arms', 'boss'],
            'hands_up': ['hands_up', 'handsup', 'surrender', 'celebration'],
            'praying': ['praying', 'pray', 'please', 'beg'],
            'peace_sign': ['peace', 'victory', 'v_sign'],
            'thumbs_up': ['thumbs_up', 'thumbsup', 'chad', 'gigachad', 'cool'],
            'fist': ['fist', 'punch', 'fight', 'angry'],
            'salute': ['salute', 'respect', 'o7'],
            'shrug': ['shrug', 'idk', 'dunno'],
            'dab': ['dab', 'dabbing'],
            'hands_on_chin': ['ragebait', 'rage', 'hands_chin', 'monkey_rage', 'screaming', 'knuckles', 'chin'],
            'mind_blown': ['mind_blown', 'whoa', 'blown'],
            'mouth_open': ['mouth', 'open', 'yelling', 'scream', 'yell', 'shouting', 'shout', 'surprised', 'surprise', 'shocked', 'shock', 'omg', 'suprised'],
            'eyes_closed': ['eyes_closed', 'closed', 'dog', 'realizing', 'realize', 'blink', 'sleeping']
        }
        
        for pose, keywords in pose_keywords.items():
            for keyword in keywords:
                if keyword in filename_lower:
                    return pose
        
        return 'neutral'
    
    def print_meme_summary(self):
        """Print meme summary"""
        print("\n📊 Pose Library:")
        print("=" * 50)
        for pose in self.poses:
            if pose in self.poses_to_memes:
                count = len(self.poses_to_memes[pose])
                if count > 0:
                    bar = "█" * min(count, 25)
                    emoji = self.get_pose_emoji(pose)
                    print(f"{emoji} {pose.replace('_', ' ').title():15} | {bar} {count}")
        print("=" * 50 + "\n")
    
    def get_pose_emoji(self, pose):
        """Get emoji for pose"""
        emojis = {
            'thinking': '🤔', 'pointing': '👉', 'facepalm': '🤦',
            'arms_crossed': '💪', 'hands_up': '🙌', 'praying': '🙏',
            'peace_sign': '✌️', 'thumbs_up': '👍', 'fist': '✊',
            'salute': '🫡', 'shrug': '🤷', 'dab': '💃', 
            'hands_on_chin': '😱', 'mind_blown': '🤯', 'mouth_open': '😮', 
            'eyes_closed': '🐶', 'neutral': '😐'
        }
        return emojis.get(pose, '🎭')
    
    def detect_pose(self, pose_landmarks, hand_landmarks_list, hand_results, face_results):
        """Detect what pose the user is doing"""
        if not pose_landmarks:
            return 'neutral'
        
        landmarks = pose_landmarks.landmark
        
        # Get key body points
        nose = landmarks[0]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_elbow = landmarks[13]
        right_elbow = landmarks[14]
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]
        
        # CHECK MOUTH OPEN FIRST (using face mesh)
        if face_results and face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            
            # Get eye landmarks for blink detection
            # Left eye: top (159), bottom (145)
            # Right eye: top (386), bottom (374)
            left_eye_top = face_landmarks.landmark[159]
            left_eye_bottom = face_landmarks.landmark[145]
            right_eye_top = face_landmarks.landmark[386]
            right_eye_bottom = face_landmarks.landmark[374]
            
            # Calculate eye openness (vertical distance)
            left_eye_open = abs(left_eye_top.y - left_eye_bottom.y)
            right_eye_open = abs(right_eye_top.y - right_eye_bottom.y)
            
            # Average eye opening
            avg_eye_open = (left_eye_open + right_eye_open) / 2
            
            # If eyes are nearly closed (threshold can be adjusted)
            if avg_eye_open < 0.012:  # Adjust threshold as needed
                return 'eyes_closed'
            
            # Get mouth landmarks
            # Upper lip: 13, Lower lip: 14
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]
            
            # Calculate vertical mouth opening
            mouth_opening = abs(lower_lip.y - upper_lip.y)
            
            # If mouth is open wide enough
            if mouth_opening > 0.03:
                return 'mouth_open'
        
        # Check hand poses with MediaPipe Hands
        if hand_landmarks_list and hand_results:
            for idx, hand_landmarks in enumerate(hand_landmarks_list):
                handedness = hand_results.multi_handedness[idx].classification[0].label
                
                # Get hand position relative to face
                hand_tip = hand_landmarks.landmark[8]  # Index finger tip
                thumb_tip = hand_landmarks.landmark[4]
                
                # HANDS ON CHIN - Fist under/near chin (ragebait pose)
                index_mcp = hand_landmarks.landmark[5]
                middle_mcp = hand_landmarks.landmark[9]
                ring_mcp = hand_landmarks.landmark[13]
                pinky_mcp = hand_landmarks.landmark[17]
                index_tip = hand_landmarks.landmark[8]
                
                # Define chin area
                chin_y_top = nose.y + 0.05
                chin_y_bottom = nose.y + 0.3
                
                # Check if knuckles are in chin region
                knuckles_in_chin_zone = 0
                knuckles = [index_mcp, middle_mcp, ring_mcp, pinky_mcp]
                
                for knuckle in knuckles:
                    in_chin_zone = chin_y_top < knuckle.y < chin_y_bottom
                    near_face_center = abs(knuckle.x - nose.x) < 0.35
                    
                    if in_chin_zone and near_face_center:
                        knuckles_in_chin_zone += 1
                
                # Detect ragebait pose
                if knuckles_in_chin_zone >= 2:
                    fingers = self.count_fingers_up(hand_landmarks, handedness)
                    fingers_curled = index_tip.y > index_mcp.y
                    
                    if fingers <= 1 and fingers_curled:
                        return 'hands_on_chin'
                
                # THINKING - Hand near chin (open hand)
                if abs(hand_tip.y - nose.y) < 0.15 and abs(hand_tip.x - nose.x) < 0.2:
                    fingers = self.count_fingers_up(hand_landmarks, handedness)
                    if fingers >= 2:
                        return 'thinking'
                
                # FACEPALM - Hand covering face
                if abs(hand_landmarks.landmark[0].y - nose.y) < 0.1:
                    return 'facepalm'
                
                # SALUTE - Hand near forehead
                if hand_tip.y < nose.y - 0.1 and abs(hand_tip.x - nose.x) < 0.15:
                    return 'salute'
                
                # THUMBS UP
                if self.is_thumbs_up(hand_landmarks, handedness):
                    return 'thumbs_up'
                
                # PEACE SIGN (check after thumbs up to avoid confusion)
                fingers_up = self.count_fingers_up(hand_landmarks, handedness)
                if fingers_up == 2:
                    # Make sure it's not thumbs up being misdetected
                    if not self.is_thumbs_up(hand_landmarks, handedness):
                        return 'peace_sign'
                
                # PRAYING - Two hands together
                if len(hand_landmarks_list) == 2:
                    hand1 = hand_landmarks_list[0].landmark[0]
                    hand2 = hand_landmarks_list[1].landmark[0]
                    if abs(hand1.x - hand2.x) < 0.1 and abs(hand1.y - hand2.y) < 0.1:
                        return 'praying'
                
                # MIND BLOWN - Both hands on sides of head
                if len(hand_landmarks_list) == 2:
                    hand1_palm = hand_landmarks_list[0].landmark[9]
                    hand2_palm = hand_landmarks_list[1].landmark[9]
                    
                    hands_at_head = (hand1_palm.y <= nose.y + 0.1 and 
                                    hand2_palm.y <= nose.y + 0.1)
                    
                    on_sides = (hand1_palm.x < nose.x - 0.15 and hand2_palm.x > nose.x + 0.15) or \
                              (hand1_palm.x > nose.x + 0.15 and hand2_palm.x < nose.x - 0.15)
                    
                    if hands_at_head and on_sides:
                        return 'mind_blown'
        
        # HANDS UP - Both wrists above shoulders
        if left_wrist.y < left_shoulder.y and right_wrist.y < right_shoulder.y:
            if abs(left_wrist.y - right_wrist.y) < 0.2:
                return 'hands_up'
        
        # ARMS CROSSED
        if (left_wrist.x > nose.x and right_wrist.x < nose.x) or \
           (right_wrist.x > nose.x and left_wrist.x < nose.x):
            if abs(left_wrist.y - right_wrist.y) < 0.15:
                return 'arms_crossed'
        
        # SHRUG
        if left_wrist.y < left_shoulder.y + 0.1 and right_wrist.y < right_shoulder.y + 0.1:
            if abs(left_wrist.x - left_shoulder.x) > 0.2 and abs(right_wrist.x - right_shoulder.x) > 0.2:
                return 'shrug'
        
        # DAB
        if (left_wrist.y < left_shoulder.y and right_elbow.y < right_shoulder.y) or \
           (right_wrist.y < right_shoulder.y and left_elbow.y < left_shoulder.y):
            return 'dab'
        
        return 'neutral'
    
    def count_fingers_up(self, hand_landmarks, handedness):
        """Count how many fingers are extended"""
        tips = [4, 8, 12, 16, 20]
        mcps = [2, 5, 9, 13, 17]
        
        fingers_up = 0
        
        # Thumb
        if handedness == 'Right':
            if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[mcps[0]].x:
                fingers_up += 1
        else:
            if hand_landmarks.landmark[tips[0]].x > hand_landmarks.landmark[mcps[0]].x:
                fingers_up += 1
        
        # Other fingers
        for i in range(1, 5):
            if hand_landmarks.landmark[tips[i]].y < hand_landmarks.landmark[mcps[i]].y:
                fingers_up += 1
        
        return fingers_up
    
    def is_thumbs_up(self, hand_landmarks, handedness):
        """Check if thumbs up gesture"""
        thumb_tip = hand_landmarks.landmark[4]
        thumb_mcp = hand_landmarks.landmark[2]
        index_tip = hand_landmarks.landmark[8]
        index_mcp = hand_landmarks.landmark[5]
        middle_tip = hand_landmarks.landmark[12]
        middle_mcp = hand_landmarks.landmark[9]
        
        # Thumb extended upward
        thumb_up = thumb_tip.y < thumb_mcp.y - 0.08
        
        # Other fingers should be curled (tips below knuckles)
        index_curled = index_tip.y > index_mcp.y
        middle_curled = middle_tip.y > middle_mcp.y
        
        return thumb_up and index_curled and middle_curled
    
    def load_and_resize_meme(self, meme_path, target_width, target_height):
        """Load and resize meme to fit screen"""
        try:
            img = cv2.imread(meme_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            
            # Add alpha channel if doesn't exist
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            
            h, w = img.shape[:2]
            
            # Scale to fit within frame
            scale = min(target_width / w, target_height / h) * 0.8
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            return resized
        except Exception as e:
            print(f"Error loading meme: {e}")
            return None
    
    def overlay_image_alpha(self, background, overlay, x, y, alpha=1.0):
        """Overlay image with alpha channel"""
        h, w = overlay.shape[:2]
        
        # Ensure overlay fits within background
        if y + h > background.shape[0]:
            h = background.shape[0] - y
            overlay = overlay[:h, :]
        if x + w > background.shape[1]:
            w = background.shape[1] - x
            overlay = overlay[:, :w]
        
        if h <= 0 or w <= 0:
            return background
        
        overlay_bgr = overlay[:, :, :3]
        overlay_mask = overlay[:, :, 3:] / 255.0
        overlay_mask = overlay_mask * alpha
        
        background_roi = background[y:y+h, x:x+w]
        
        for c in range(3):
            background_roi[:, :, c] = (overlay_bgr[:, :, c] * overlay_mask[:, :, 0] +
                                      background_roi[:, :, c] * (1 - overlay_mask[:, :, 0]))
        
        return background
    
    def draw_ui(self, frame, pose, fps):
        """Draw minimal UI"""
        h, w = frame.shape[:2]
        
        # Only show pose name if not neutral
        if pose != 'neutral':
            emoji = self.get_pose_emoji(pose)
            pose_display = pose.replace('_', ' ').title()
            
            text = f"{emoji} {pose_display}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            
            bg_x1 = 10
            bg_y1 = 10
            bg_x2 = bg_x1 + text_size[0] + 20
            bg_y2 = bg_y1 + text_size[1] + 20
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
            
            cv2.putText(frame, text, (20, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # FPS counter
        cv2.putText(frame, f"{fps:.0f}", 
                   (w - 50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Controls
        cv2.putText(frame, "Q=Quit | R=Reload", 
                   (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """Main loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n🎬 Starting Pose-Based Meme Generator!")
        print("=" * 60)
        print("🎭 MAKE THESE GESTURES TO SEE MEMES:")
        print("   🐶 Eyes Closed - CLOSE YOUR EYES / BLINK")
        print("   😮 Mouth Open - OPEN YOUR MOUTH WIDE!")
        print("   😱 Ragebait - FIST UNDER CHIN")
        print("   🤔 Thinking - Open hand on chin")
        print("   👍 Thumbs Up - Show thumbs up")
        print("   🤯 Mind Blown - Both hands on sides of head")
        print("   ✌️ Peace Sign - Two fingers")
        print("=" * 60 + "\n")
        
        last_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            pose_results = self.pose.process(rgb_frame)
            hand_results = self.hands.process(rgb_frame)
            face_results = self.face_mesh.process(rgb_frame)
            
            # Draw hand landmarks
            hand_landmarks_list = []
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style())
                    hand_landmarks_list.append(hand_landmarks)
            
            # Detect pose
            detected_pose = self.detect_pose(
                pose_results.pose_landmarks,
                hand_landmarks_list,
                hand_results,
                face_results
            )
            
            # Smooth pose detection
            self.pose_history.append(detected_pose)
            if len(self.pose_history) >= 3:
                pose_counts = {}
                for p in self.pose_history:
                    pose_counts[p] = pose_counts.get(p, 0) + 1
                smoothed_pose = max(pose_counts, key=pose_counts.get)
                
                # Trigger meme ONLY on new non-neutral pose
                if smoothed_pose != self.current_pose and smoothed_pose != 'neutral':
                    self.current_pose = smoothed_pose
                    self.meme_display_counter = self.meme_display_duration
                    self.meme_fade_counter = 0
                    
                    # Load new meme
                    meme_paths = self.poses_to_memes.get(self.current_pose, [])
                    if not meme_paths:
                        meme_paths = self.poses_to_memes.get('neutral', [])
                    
                    if meme_paths:
                        meme_path = random.choice(meme_paths)
                        self.current_meme = self.load_and_resize_meme(meme_path, w, h)
                        print(f"🎭 {self.get_pose_emoji(self.current_pose)} {self.current_pose.upper()}")
                
                elif smoothed_pose == 'neutral':
                    # When returning to neutral, stop showing meme immediately
                    self.current_pose = 'neutral'
                    self.meme_display_counter = 0
                    self.current_meme = None
            
            # Show meme if active
            if self.meme_display_counter > 0:
                self.meme_display_counter -= 1
                self.meme_fade_counter += 1
                
                if self.current_meme is not None:
                    meme_h, meme_w = self.current_meme.shape[:2]
                    
                    # Center meme
                    x = (w - meme_w) // 2
                    y = (h - meme_h) // 2
                    
                    # Calculate fade alpha
                    if self.meme_fade_counter < self.meme_fade_duration:
                        alpha = self.meme_fade_counter / self.meme_fade_duration
                    elif self.meme_display_counter < self.meme_fade_duration:
                        alpha = self.meme_display_counter / self.meme_fade_duration
                    else:
                        alpha = 1.0
                    
                    frame = self.overlay_image_alpha(frame, self.current_meme, x, y, alpha)
            
            # FPS
            current_time = time.time()
            fps = 1 / max(current_time - last_time, 0.001)
            last_time = current_time
            self.fps_history.append(fps)
            avg_fps = sum(self.fps_history) / len(self.fps_history)
            
            # Draw UI
            frame = self.draw_ui(frame, self.current_pose if self.meme_display_counter > 0 else 'neutral', avg_fps)
            
            cv2.imshow('🎭 Pose Meme Generator', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('r') or key == ord('R'):
                print("\n🔄 Reloading...")
                if os.path.exists(self.cache_file):
                    os.remove(self.cache_file)
                self.load_or_categorize_memes()
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Done!")

if __name__ == "__main__":
    print("=" * 60)
    print("🎭 POSE-BASED MEME GENERATOR (REACTIVE MODE)")
    print("=" * 60)
    print("📦 Required: pip install opencv-python mediapipe")
    print("=" * 60)
    print()
    
    generator = PoseMemeGenerator()
    generator.run()