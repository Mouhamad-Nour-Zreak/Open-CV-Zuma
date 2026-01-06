import cv2 as cv
import matplotlib.pyplot as plt
import math

from core.path_detection import PathDetection
from OpenCV_FW.Open_CV_FW import readImage


class PathDetectionTesting:
    def __init__(self, path_detector):
        """
        Args:
            path_detector: An instance of your PathDetection class.
        """
        self.detector = path_detector

    def test_on_snapshots(self, snapshots):
        """
        Detects path for a list of images and plots each stage.

        Args:
            snapshots: List of numpy arrays (BGR frames).
        """
        num_images = len(snapshots)
        # 5 steps to show per image: Original, Enhanced, Segmented, Skeleton, Final List
        rows = num_images
        cols = 5

        fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
        fig.suptitle('Zuma Path Detection Pipeline Testing', fontsize=16)

        # Ensure axes is a 2D array even for a single image
        if rows == 1:
            axes = axes.reshape(1, -1)

        for i, frame in enumerate(snapshots):
            # Execute pipeline steps individually for visualization
            enhanced = self.detector.step1_enhance(frame)
            segmented = self.detector.step2_segmentation(enhanced)
            cleaned = self.detector.step3_clean(segmented)
            skeleton = self.detector.step4_skeletonize(cleaned)
            ordered_list = self.detector.step5_order_path(skeleton)

            # --- Plotting ---
            # 1. Original (Convert BGR to RGB for correct colors)
            axes[i, 0].imshow(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
            axes[i, 0].set_title(f"Image {i+1}: Original")

            # 2. Enhanced (Grayscale)
            axes[i, 1].imshow(enhanced, cmap='gray')
            axes[i, 1].set_title("Enhanced (CLAHE)")

            # 3. Segmented (Binary)
            axes[i, 2].imshow(cleaned, cmap='gray')
            axes[i, 2].set_title("Segmented & Cleaned")

            # 4. Skeleton
            axes[i, 3].imshow(skeleton, cmap='gray')
            axes[i, 3].set_title("Path Skeleton")

            # 5. Final Path List Overlay
            # Draw the original image and plot the ordered coordinates as a line
            axes[i, 4].imshow(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
            if ordered_list:
                # Unpack (x, y) coordinates for plotting
                px, py = zip(*ordered_list)
                axes[i, 4].plot(px, py, color='yellow',
                                linewidth=4, marker='o', markersize=10, label='Detected Path')
            axes[i, 4].set_title(f"Final Path ({len(ordered_list)} pts)")

            # Turn off axes for cleaner visualization
            for j in range(cols):
                axes[i, j].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()


if __name__ == "__main__":
    img1 = readImage("testing/path_testing/snapshots/image.png")
    # img2 = readImage("./snapshots/2.png")
    detector = PathDetection()
    tester = PathDetectionTesting(detector)
    tester.test_on_snapshots([img1])
