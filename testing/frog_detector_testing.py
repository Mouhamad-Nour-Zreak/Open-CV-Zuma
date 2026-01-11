import cv2 as cv
import matplotlib.pyplot as plt
import os
import glob
from core.color_recognition import ColorClassifier

class FrogDetectorTesting:
    def __init__(self, frog_detector):
        """
        Args:
            frog_detector: An instance of your FrogDetector class.
        """
        self.detector = frog_detector

    def test_on_folder(self, folder_path):
        """
        Loads all images from a folder, detects the frog, and plots subplots.
        """
        # Get all image paths from the folder
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))

        if not image_files:
            print(f"No images found in {folder_path}")
            return

        num_images = len(image_files)
        cols = 3
        rows = (num_images + cols - 1) // cols

        plt.figure(figsize=(24, 5 * rows))
        plt.suptitle("Frog Detection Testing (ORB Feature Matching)", fontsize=16)

        for i, img_path in enumerate(image_files):
            frame = cv.imread(img_path)
            if frame is None:
                continue

            # Copy frame for drawing
            output_frame = frame.copy()
            
            # Use your detector to find the center
            # Note: You might need to modify your detect() to return the 'dst' corners 
            # for a bounding box, or just plot the center.
            center = self.detector.detect(frame)
            ball_geom = self.detector.get_current_ball(frame)
            if ball_geom:
                bx, by, br, _ = ball_geom
                color_name, rgb = ColorClassifier().classify_pixel(frame, bx, by)
                print(f"Frog is holding a {color_name} ball")
            # Convert to RGB for Matplotlib
            frame_rgb = cv.cvtColor(output_frame, cv.COLOR_BGR2RGB)

            plt.subplot(rows, cols, i + 1)
            plt.imshow(frame_rgb)
            
            if center:
                # Draw a crosshair or circle at the detected center
                plt.scatter(center[0], center[1], c='red', s=100, marker='x', label='Frog Center')
                plt.title(f"Detected at: {center}")
            else:
                plt.title("Not Detected")
            
            plt.axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()



if __name__ == "__main__":
    from core.frog_detection import FrogDetector

    # Initialize the actual detector with your template
    frog_logic = FrogDetector("templates/frog")
    
    # Initialize the tester
    tester = FrogDetectorTesting(frog_logic)
    
    # Run tests
    tester.test_on_folder("testing/frog_snapshots/")