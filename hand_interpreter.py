import cv2
import mediapipe as mp


class HandDetector:
    """Hand detection and gesture recognition using MediaPipe"""
    
    def __init__(self, mode=False, max_hands=2, detection_con=0.7, track_con=0.7):
        """
        Initialize hand detector
        
        Args:
            mode: Static image mode (False for video)
            max_hands: Maximum number of hands to detect
            detection_con: Minimum detection confidence
            track_con: Minimum tracking confidence
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None
        
        # Landmark indices
        self.tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        self.pip_ids = [3, 6, 10, 14, 18]
    
    def find_hands(self, img, draw=True):
        """
        Detect hands in image
        
        Args:
            img: Input image (BGR)
            draw: Whether to draw landmarks
            
        Returns:
            Image with drawn landmarks
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )
        
        return img
    
    def find_position(self, img, hand_no=0):
        """
        Get landmark positions for a specific hand
        
        Args:
            img: Input image
            hand_no: Hand index (0 for first hand, 1 for second)
            
        Returns:
            List of landmarks [[id, x, y], ...]
        """
        lm_list = []
        
        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                hand = self.results.multi_hand_landmarks[hand_no]
                h, w, c = img.shape
                
                for id, lm in enumerate(hand.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append([id, cx, cy])
        
        return lm_list
    
    def get_hand_type(self, hand_no=0):
        """
        Get hand type (Left or Right)
        
        Args:
            hand_no: Hand index
            
        Returns:
            'Left' or 'Right'
        """
        if self.results.multi_handedness:
            if hand_no < len(self.results.multi_handedness):
                return self.results.multi_handedness[hand_no].classification[0].label
        return None
    
    def count_fingers(self, hand_no=0):
        """
        Count extended fingers
        
        Args:
            hand_no: Hand index
            
        Returns:
            List of finger states [thumb, index, middle, ring, pinky]
            1 = extended, 0 = folded
        """
        if not self.results.multi_hand_landmarks:
            return []
        
        if hand_no >= len(self.results.multi_hand_landmarks):
            return []
        
        hand_landmarks = self.results.multi_hand_landmarks[hand_no].landmark
        handedness = self.get_hand_type(hand_no)
        
        fingers = []
        
        # Thumb - check horizontal position
        if handedness == "Right":
            if hand_landmarks[self.tip_ids[0]].x < hand_landmarks[self.tip_ids[0] - 1].x:
                fingers.append(1)
            else:
                fingers.append(0)
        else:  # Left hand
            if hand_landmarks[self.tip_ids[0]].x > hand_landmarks[self.tip_ids[0] - 1].x:
                fingers.append(1)
            else:
                fingers.append(0)
        
        # Other fingers - check if tip is above pip
        for i in range(1, 5):
            if hand_landmarks[self.tip_ids[i]].y < hand_landmarks[self.pip_ids[i]].y:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return fingers
    
    def detect_gesture(self, fingers):
        """
        Detect gesture based on finger states
        
        Args:
            fingers: List of finger states [thumb, index, middle, ring, pinky]
            
        Returns:
            Gesture name as string
        """
        if not fingers:
            return "No Hand"
        
        if fingers == [0, 1, 1, 0, 0]:
            return "Peace Sign "
        elif fingers == [1, 0, 0, 0, 0]:
            return "Thumbs Up "
        elif fingers == [0, 1, 0, 0, 0]:
            return "Pointing "
        elif fingers == [1, 1, 1, 1, 1]:
            return "Hello"
        elif fingers == [0, 0, 0, 0, 0]:
            return "Fist "
        elif fingers == [1, 1, 0, 0, 0]:
            return "Two Fingers"
        elif fingers == [0, 1, 1, 1, 0]:
            return "Three Fingers"
        elif fingers == [0, 1, 1, 1, 1]:
            return "Four Fingers"
        elif fingers == [1, 0, 0, 0, 1]:
            return "Rock On "
        elif fingers == [0, 1, 0, 0, 1]:
            return "Rock "
        else:
            return "Unknown"
    
    def get_hand_bbox(self, img, hand_no=0):
        """
        Get bounding box for hand
        
        Args:
            img: Input image
            hand_no: Hand index
            
        Returns:
            Tuple (x_min, y_min, x_max, y_max)
        """
        if not self.results.multi_hand_landmarks:
            return None
        
        if hand_no >= len(self.results.multi_hand_landmarks):
            return None
        
        hand = self.results.multi_hand_landmarks[hand_no]
        h, w, c = img.shape
        
        x_min = int(min([lm.x for lm in hand.landmark]) * w)
        y_min = int(min([lm.y for lm in hand.landmark]) * h)
        x_max = int(max([lm.x for lm in hand.landmark]) * w)
        y_max = int(max([lm.y for lm in hand.landmark]) * h)
        
        return (x_min, y_min, x_max, y_max)