import cv2
import time
from hand_interpreter import HandDetector


def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initialize hand detector
    detector = HandDetector(max_hands=2, detection_con=0.7, track_con=0.7)
    
    prev_time = 0
    
    print("Hand Gesture Recognition Started!")
    print("Try: Peace Sign, Thumbs Up, Pointing, Open Hand, Fist")
    print("Press 'q' to quit")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect hands
        frame = detector.find_hands(frame)
        
        # Process each detected hand
        if detector.results.multi_hand_landmarks:
            for hand_no in range(len(detector.results.multi_hand_landmarks)):
                # Get hand type
                hand_type = detector.get_hand_type(hand_no)
                
                # Count fingers
                fingers = detector.count_fingers(hand_no)
                
                # Detect gesture
                gesture = detector.detect_gesture(fingers)
                
                # Get bounding box
                bbox = detector.get_hand_bbox(frame, hand_no)
                
                if bbox:
                    x_min, y_min, x_max, y_max = bbox
                    
                    # Display gesture text above hand
                    text = f"{hand_type}: {gesture}"
                    cv2.putText(frame, text, (x_min, y_min - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), 
                                (0, 255, 0), 2)
        
        # Calculate and display FPSq
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Show frame
        cv2.imshow("Hand Gesture Recognition", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()