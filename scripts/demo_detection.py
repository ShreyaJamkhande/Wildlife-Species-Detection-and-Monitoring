"""
Simple demonstration script for wildlife detection.
Run this to test the detection pipeline on a sample image or webcam.
"""

import cv2
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing import ImageProcessor
from detection import YOLODetector
from utils import get_logger

logger = get_logger(__name__)


def demo_image_detection(image_path: str):
    """
    Run detection on a single image.
    
    Args:
        image_path: Path to input image
    """
    logger.info(f"Running detection on image: {image_path}")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return
    
    logger.info(f"Image loaded: {image.shape}")
    
    # Initialize preprocessor
    preprocessor = ImageProcessor()
    
    # Initialize detector
    detector = YOLODetector(model_size='n', device='cpu')  # Use nano model for speed
    
    # Preprocess image
    processed = preprocessor.preprocess_for_detection(image, target_size=(640, 640))
    
    # Run detection
    logger.info("Running detection...")
    detections = detector.detect(processed)
    
    logger.info(f"Found {len(detections)} detections")
    
    # Print detections
    for i, det in enumerate(detections, 1):
        logger.info(f"  {i}. {det}")
    
    # Draw detections on original image
    result_image = detector.draw_detections(image, detections)
    
    # Save result
    output_path = Path(image_path).parent / f"{Path(image_path).stem}_detected.jpg"
    cv2.imwrite(str(output_path), result_image)
    logger.info(f"Result saved to: {output_path}")
    
    # Display result
    cv2.imshow("Detection Result", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def demo_webcam_detection():
    """Run live detection on webcam feed."""
    logger.info("Starting webcam detection demo")
    logger.info("Press 'q' to quit")
    
    # Initialize detector
    detector = YOLODetector(model_size='n', device='cpu')
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        logger.error("Failed to open webcam")
        return
    
    fps_counter = 0
    import time
    start_time = time.time()
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read frame")
            break
        
        # Run detection
        detections = detector.detect(frame)
        
        # Draw detections
        result_frame = detector.draw_detections(frame, detections)
        
        # Calculate FPS
        fps_counter += 1
        if fps_counter % 30 == 0:
            elapsed = time.time() - start_time
            fps = fps_counter / elapsed
            logger.info(f"FPS: {fps:.2f} | Detections: {len(detections)}")
        
        # Display result
        cv2.imshow("Webcam Detection", result_frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    logger.info("Webcam detection demo ended")


def demo_create_sample_image():
    """Create a sample test image with shapes for testing."""
    logger.info("Creating sample test image")
    
    # Create blank image
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw some shapes
    cv2.rectangle(img, (50, 50), (200, 200), (0, 255, 0), -1)
    cv2.circle(img, (400, 300), 80, (255, 0, 0), -1)
    cv2.ellipse(img, (500, 120), (60, 100), 45, 0, 360, (0, 0, 255), -1)
    
    # Add text
    cv2.putText(
        img,
        "Sample Test Image",
        (150, 400),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 0),
        3
    )
    
    # Save image
    output_path = Path("data/raw/sample_test.jpg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)
    
    logger.info(f"Sample image created: {output_path}")
    return str(output_path)


if __name__ == "__main__":
    print("=" * 60)
    print("Wildlife Monitoring System - Detection Demo")
    print("=" * 60)
    print()
    print("Choose a demo mode:")
    print("1. Image detection (creates sample image)")
    print("2. Webcam detection (requires webcam)")
    print("3. Custom image detection")
    print()
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == '1':
        # Create sample image and detect
        sample_path = demo_create_sample_image()
        demo_image_detection(sample_path)
    
    elif choice == '2':
        # Webcam detection
        demo_webcam_detection()
    
    elif choice == '3':
        # Custom image
        image_path = input("Enter image path: ").strip()
        if Path(image_path).exists():
            demo_image_detection(image_path)
        else:
            print(f"Error: Image not found: {image_path}")
    
    else:
        print("Invalid choice")
