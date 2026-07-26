import cv2
from collections import defaultdict

class AnimalCounter:
    """
    Advanced Counter for Wildlife Detection.
    Tracks both unique animals (using DeepSORT track_id) and total appearances.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        """1. Reset functionality for a new video."""
        self.counted_ids = set()
        self.unique_counts = defaultdict(int)
        self.total_counts = defaultdict(int)

    def update(self, class_name, track_id=None):
        """
        Update counts based on a single detection.
        
        Args:
            class_name (str): The class name of the detected animal.
            track_id (int or None): The unique tracking ID from DeepSORT.
                If None, it only contributes to the total appearance count.
        """
        if not class_name:
            return

        # Always update total appearance count
        self.total_counts[class_name] += 1
        
        # Update unique count only if track_id is valid
        if track_id is not None:
            unique_key = f"{class_name}_{track_id}"
            if unique_key not in self.counted_ids:
                self.counted_ids.add(unique_key)
                self.unique_counts[class_name] += 1

    def process_frame(self, detections):
        """
        Process all detections in a single frame.
        
        Args:
            detections (list): Detections for the current frame.
        """
        for det in detections:
            if isinstance(det, dict):
                self.update(det.get("class_name"), det.get("track_id"))
            else:
                self.update(getattr(det, "class_name", None), getattr(det, "track_id", None))

    def draw_counts(self, frame, x_offset=15, y_offset=30):
        """
        3. Real-time display using OpenCV.
        Draws the current counts (Unique & Total) on the OpenCV video frame.
        
        Args:
            frame: The OpenCV frame/image.
            x_offset: Starting X coordinate for the text overlay.
            y_offset: Starting Y coordinate for the text overlay.
            
        Returns:
            frame: The annotated OpenCV frame.
        """
        # Get all unique class names seen so far
        all_classes = set(self.unique_counts.keys()).union(self.total_counts.keys())
        
        if not all_classes:
            return frame
            
        # Sort classes by unique count, then total count, and limit to top 10 to avoid covering the whole screen
        sorted_classes = sorted(list(all_classes), key=lambda c: (self.unique_counts.get(c, 0), self.total_counts.get(c, 0)), reverse=True)
        if len(sorted_classes) > 10:
            sorted_classes = sorted_classes[:10]
            
        font_scale = 0.55
        thickness = 1
        line_height = 25
        
        # Calculate max text width
        max_text_width = 0
        display_texts = []
        for cls in sorted_classes:
            u_count = self.unique_counts.get(cls, 0)
            t_count = self.total_counts.get(cls, 0)
            text = f"{cls.capitalize()}  |  Unique: {u_count}  |  Total: {t_count}"
            display_texts.append(text)
            (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            if w > max_text_width:
                max_text_width = w
                
        # Draw a semi-transparent background panel for all text
        overlay = frame.copy()
        panel_width = max_text_width + 30
        panel_height = 20 + (len(display_texts) * line_height)
        
        cv2.rectangle(overlay, (x_offset - 10, y_offset - 25), 
                      (x_offset - 10 + panel_width, y_offset - 25 + panel_height), 
                      (0, 0, 0), cv2.FILLED)
        
        # Apply the overlay with 50% opacity
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Draw the text on top
        for idx, text in enumerate(display_texts):
            y = y_offset + (idx * line_height)
            # Use a striking green for text
            cv2.putText(frame, text, (x_offset, y), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
                        
        return frame

    def print_summary(self):
        """5. Final print output."""
        print("\n" + "═"*40)
        print("📊 FINAL COUNT SUMMARY")
        print("═"*40)
        
        all_classes = set(self.unique_counts.keys()).union(self.total_counts.keys())
        if not all_classes:
            print("No animals detected.")
            return
            
        for cls in sorted(all_classes):
            u_count = self.unique_counts.get(cls, 0)
            t_count = self.total_counts.get(cls, 0)
            print(f"{cls.capitalize()} -> Unique: {u_count}, Total: {t_count}")
        print("═"*40 + "\n")


# ---------------------------------------------------------
# EXAMPLE USAGE / PIPELINE INTEGRATION
# ---------------------------------------------------------
if __name__ == "__main__":
    # Example showing 2. Integration into pipeline AFTER tracking
    
    # Initialize the counter for a new video
    counter = AnimalCounter()

    # Simulate Frame 1 (1 Tiger appears, gets ID 1)
    simulated_detections_f1 = [
        {"class_name": "tiger", "track_id": 1, "bbox": [10, 20, 100, 200]}
    ]
    counter.process_frame(simulated_detections_f1)

    # Simulate Frame 2 (Same Tiger ID 1 is tracked, plus a Lion ID 2)
    simulated_detections_f2 = [
        {"class_name": "tiger", "track_id": 1, "bbox": [12, 22, 102, 202]},
        {"class_name": "lion", "track_id": 2, "bbox": [50, 50, 150, 250]}
    ]
    counter.process_frame(simulated_detections_f2)

    # Simulate Frame 3 (Tiger ID 1 lost/missing track_id temporarily, 
    # and a NEW Tiger ID 3 appears)
    simulated_detections_f3 = [
        {"class_name": "tiger", "track_id": None, "bbox": [15, 25, 105, 205]}, # Track failed
        {"class_name": "tiger", "track_id": 3, "bbox": [300, 300, 400, 400]}   # New tiger
    ]
    counter.process_frame(simulated_detections_f3)

    # Test printing final summary
    counter.print_summary()
    
    # Expected Expected Output:
    # Lion -> Unique: 1, Total: 1
    # Tiger -> Unique: 2, Total: 4 (ID 1 twice, ID 3 once, None once)
