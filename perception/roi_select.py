#!/usr/bin/env python3
"""
Simple ROI Selection Tool
Click and drag to select region of interest.
Press ENTER or SPACE to confirm, 'r' to reset, 'q' or ESC to quit.
"""

import cv2
import numpy as np

# Set to True to use RealSense camera, False to use a test image
USE_REALSENSE = True

def get_realsense_frame():
    """Capture a single frame from RealSense camera."""
    import pyrealsense2 as rs
    
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    
    pipeline.start(config)
    
    try:
        # Wait for a coherent frame
        for _ in range(30):  # Skip first 30 frames for auto-exposure
            pipeline.wait_for_frames()
        
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        
        if not color_frame:
            return None
            
        color_image = np.asanyarray(color_frame.get_data())
        return color_image
    finally:
        pipeline.stop()

def get_test_image():
    """Create a test image if no camera available."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:] = (50, 50, 50)
    
    # Draw grid
    for x in range(0, 1280, 100):
        cv2.line(img, (x, 0), (x, 720), (80, 80, 80), 1)
        cv2.putText(img, str(x), (x+5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    for y in range(0, 720, 100):
        cv2.line(img, (0, y), (1280, y), (80, 80, 80), 1)
        cv2.putText(img, str(y), (5, y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    cv2.putText(img, "Test Image (1280x720)", (500, 360), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img

def select_roi(image):
    """Interactive ROI selection."""
    print("\n" + "="*50)
    print("ROI SELECTION TOOL")
    print("="*50)
    print("Instructions:")
    print("  - Click and drag to select ROI")
    print("  - Press ENTER or SPACE to confirm")
    print("  - Press 'r' to reset selection")
    print("  - Press 'q' or ESC to quit")
    print("="*50 + "\n")
    
    window_name = "Select ROI - Press ENTER to confirm"
    
    # Use OpenCV's built-in ROI selector
    roi = cv2.selectROI(window_name, image, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    
    if roi[2] > 0 and roi[3] > 0:  # Valid selection
        x, y, w, h = roi
        x_min, y_min = int(x), int(y)
        x_max, y_max = int(x + w), int(y + h)
        
        return {
            'x_min': x_min,
            'y_min': y_min,
            'x_max': x_max,
            'y_max': y_max,
            'enabled': True,
        }
    return None

def main():
    print("Capturing image...")
    
    if USE_REALSENSE:
        try:
            image = get_realsense_frame()
            if image is None:
                print("Failed to capture from RealSense, using test image")
                image = get_test_image()
        except Exception as e:
            print(f"RealSense error: {e}")
            print("Using test image instead")
            image = get_test_image()
    else:
        image = get_test_image()
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    roi = select_roi(image)
    
    if roi:
        print("\n" + "="*50)
        print("SELECTED ROI:")
        print("="*50)
        print(f"""ROI = {{
    'x_min': {roi['x_min']},
    'y_min': {roi['y_min']},
    'x_max': {roi['x_max']},
    'y_max': {roi['y_max']},
    'enabled': True,
}}""")
        print("="*50)
        
        # Show preview
        preview = image.copy()
        cv2.rectangle(preview, 
                      (roi['x_min'], roi['y_min']), 
                      (roi['x_max'], roi['y_max']), 
                      (0, 255, 0), 2)
        
        # Add ROI info text
        text = f"ROI: ({roi['x_min']}, {roi['y_min']}) to ({roi['x_max']}, {roi['y_max']})"
        cv2.putText(preview, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Selected ROI - Press any key to close", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No ROI selected.")

if __name__ == "__main__":
    main()