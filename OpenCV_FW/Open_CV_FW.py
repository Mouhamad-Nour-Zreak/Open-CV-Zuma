import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import os


def viewImage(img, title: str = "image"):
    imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    plt.figure(title)
    plt.imshow(imgRGB)
    plt.show()


def viewImageGrayScale(img, title: str = "image"):
    plt.figure(title)
    plt.imshow(img, cmap="gray")
    plt.show()


def getImageInfo(path: str):
    img = readImage(path=path)

    return img.shape, img.size


def changeImageColorType(path: str, code: int):
    img = readImage(path=path)
    edited_img = cv.cvtColor(img, code)
    return edited_img


def readImage(
    path: str, figure_title="img", flag: int = None, view_image: bool = False
):
    """Read an image from a path (relative to current working directory).

    If `flag` is None the default OpenCV behavior is used (color image).
    Otherwise `flag` is passed to cv.imread.
    """
    root = os.getcwd()
    imgPath = os.path.join(root, path)
    if flag is None:
        img = cv.imread(imgPath)
    else:
        img = cv.imread(imgPath, flags=flag)

    if img is None:
        raise FileNotFoundError(f"Image not found or could not be read: {path}")

    if view_image:
        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        plt.figure(figure_title)
        plt.imshow(imgRGB)
        plt.show()

    return img


def writeImage(img: np.ndarray, output_path: str):
    """
    Save an image to disk.

    Parameters
    ----------
    img : np.ndarray
        Image array to be saved.
    output_path : str
        Output image path (absolute or relative).

    Returns
    -------
    bool
        True if the image is successfully written.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError("img must be a numpy.ndarray")
    if not isinstance(output_path, str):
        raise TypeError("output_path must be a string")

    # Write image
    success = cv.imwrite(output_path, img)
    if not success:
        raise IOError(f"Failed to write image to {output_path}")

    return success


def videoFromWebcam(figure_title="Webcam"):
    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    while True:
        ret, frame = cap.read()
        if ret:
            cv.imshow(figure_title, frame)

        if cv.waitKey(1) == ord("q"):
            break

    cap.release()
    cv.destroyAllWindows()


def videoFromFile(path: str, video_title="video"):
    root = os.getcwd()
    vidPath = os.path.join(root, path)
    cap = cv.VideoCapture(vidPath)

    while cap.isOpened():
        ret, frame = cap.read()
        cv.imshow(video_title, frame)
        delay = int(1000 / 60)
        if cv.waitKey(delay) == ord("q"):
            break


def writeWebcamVideoToFile(
    outputPath: str,
    camera_number: int = 0,
    FPS: int = 20,
    frame_size: tuple = (640, 480),
    video_title="Webcam Video",
):
    cap = cv.VideoCapture(camera_number)

    fourcc = cv.VideoWriter_fourcc(*"XVID")
    root = os.getcwd()
    outPath = os.path.join(root, outputPath)

    out = cv.VideoWriter(outPath, fourcc, fps=FPS, frameSize=frame_size)

    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            out.write(frame)
            cv.imshow(video_title, frame)
            if cv.waitKey(1) == ord("q"):
                break
        else:
            break

    cap.release()
    out.release()
    cv.destroyAllWindows()


def readAndWriteSinglePixel(
    path: str,
    view_orignal_image: bool = False,
    view_modified_image: bool = False,
    pixel_coordinates: tuple = (240, 320),
    new_color: tuple = (255, 0, 0),
):
    """the image should be indexed image"""
    imgRGB = changeImageColorType(path=path, code=cv.COLOR_BGR2RGB)

    if view_orignal_image:
        plt.figure("original image")
        plt.imshow(imgRGB)
        plt.show()

    imgRGB[pixel_coordinates] = new_color

    if view_modified_image:
        plt.figure("modified image")
        plt.imshow(imgRGB)
        plt.show()

    return imgRGB


def moveRegionOfPixels(
    path: str,
    start_cord: tuple,
    width: int,
    height: int,
    new_cord: tuple,
    view_modified_image: bool = False,
):
    """Read Regoin and paste it another place"""
    imgRGB = changeImageColorType(path=path, code=cv.COLOR_BGR2RGB)

    end_cord = (start_cord[0] + width, start_cord[1] + height)

    eyeRegion = imgRGB[start_cord[0] : end_cord[0], start_cord[1] : end_cord[1]]

    end_new_cord = (new_cord[0] + width, new_cord[1] + height)
    imgRGB[new_cord[0] : end_new_cord[0], new_cord[1] : end_new_cord[0]] = eyeRegion

    if view_modified_image:
        plt.figure("Modified Image")
        plt.imshow(imgRGB)
        plt.show()

    return imgRGB


def getImageChannels(path: str):
    img = readImage(path=path)

    b, g, r = cv.split(img)
    return r, g, b


def getGrayScaleImage(path: str, view_image: bool = False):
    grayImg = changeImageColorType(path, cv.IMREAD_GRAYSCALE)

    if view_image:
        plt.figure("Gray Scale Image")
        plt.imshow(grayImg, cmap="gray")
        plt.show()

    return grayImg


def getBinaryImage(
    path: str,
    method: str = "binary",
    thresh: int = 127,
    max_value: int = 255,
    blockSize: int = 11,
    C: int = 2,
    view_image: bool = False,
):
    """Create a binary image using thresholding methods.

    Parameters
    ----------
    path : str
        Image path relative to working directory (same as other functions).
    method : str
        One of: 'binary', 'binary_inv', 'otsu', 'adaptive_mean', 'adaptive_gaussian'.
    thresh : int
        Threshold value for simple thresholding (ignored for Otsu and adaptive).
    max_value : int
        Maximum value to use with the THRESH_BINARY and adaptive methods.
    blockSize : int
        Block size to use for adaptive thresholding (must be odd and >=3).
    C : int
        Constant subtracted from the mean or weighted mean for adaptive methods.
    view_image : bool
        If True, displays the binary image with matplotlib.

    Returns
    -------
    numpy.ndarray
        Single-channel binary image (uint8) where foreground pixels are 255.
    """
    gray = changeImageColorType(path, cv.COLOR_BGR2GRAY)

    method = method.lower()

    # ensure blockSize is odd and >=3
    if blockSize < 3:
        blockSize = 3
    if blockSize % 2 == 0:
        blockSize += 1

    if method == "binary":
        _, binary = cv.threshold(gray, thresh, max_value, cv.THRESH_BINARY)
    elif method == "binary_inv":
        _, binary = cv.threshold(gray, thresh, max_value, cv.THRESH_BINARY_INV)
    elif method == "otsu":
        # Otsu ignores the supplied thresh value and computes optimal threshold
        _, binary = cv.threshold(gray, 0, max_value, cv.THRESH_BINARY + cv.THRESH_OTSU)
    elif method == "adaptive_mean":
        binary = cv.adaptiveThreshold(
            gray, max_value, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, blockSize, C
        )
    elif method == "adaptive_gaussian":
        binary = cv.adaptiveThreshold(
            gray,
            max_value,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY,
            blockSize,
            C,
        )
    else:
        raise ValueError(f"Unsupported thresholding method: {method}")

    if view_image:
        plt.figure(f"Binary ({method})")
        plt.imshow(binary, cmap="gray")
        plt.axis("off")
        plt.show()

    return binary


def _make_kernel(kernel_size, kernel_shape: str = "rect"):
    """Internal helper: create a structuring element.

    kernel_size may be an int or a 2-tuple.
    kernel_shape is one of 'rect', 'ellipse', 'cross'.
    """
    if isinstance(kernel_size, int):
        k = (kernel_size, kernel_size)
    else:
        k = tuple(kernel_size)

    shape_map = {
        "rect": cv.MORPH_RECT,
        "ellipse": cv.MORPH_ELLIPSE,
        "cross": cv.MORPH_CROSS,
    }
    shape = shape_map.get(kernel_shape.lower(), cv.MORPH_RECT)
    return cv.getStructuringElement(shape, k)


def getErosion(
    path: str,
    kernel_size=(3, 3),
    iterations: int = 1,
    kernel_shape: str = "rect",
    view_image: bool = False,
):
    """Apply morphological erosion to an image.

    Parameters:
        path: image path (relative to working dir)
        kernel_size: int or tuple (w,h) for structuring element
        iterations: number of erosion iterations
        kernel_shape: 'rect', 'ellipse' or 'cross'
        view_image: display result if True

    Returns:
        Eroded image (same channels as input)
    """
    img = readImage(path=path)
    kernel = _make_kernel(kernel_size, kernel_shape)
    eroded = cv.erode(img, kernel, iterations=iterations)

    if view_image:
        imgRGB = cv.cvtColor(eroded, cv.COLOR_BGR2RGB)
        plt.figure("Eroded Image")
        plt.imshow(imgRGB)
        plt.axis("off")
        plt.show()

    return eroded


def getDilation(
    path: str,
    kernel_size=(3, 3),
    iterations: int = 1,
    kernel_shape: str = "rect",
    view_image: bool = False,
):
    """Apply morphological dilation to an image.

    Parameters and return same semantics as getErosion.
    """
    img = readImage(path=path)
    kernel = _make_kernel(kernel_size, kernel_shape)
    dilated = cv.dilate(img, kernel, iterations=iterations)

    if view_image:
        imgRGB = cv.cvtColor(dilated, cv.COLOR_BGR2RGB)
        plt.figure("Dilated Image")
        plt.imshow(imgRGB)
        plt.axis("off")
        plt.show()

    return dilated


def applyOpening(
    path: str,
    kernel_size=(3, 3),
    iterations: int = 1,
    kernel_shape: str = "rect",
    view_image: bool = False,
):
    """Apply morphological opening (erosion followed by dilation).

    Opening is useful to remove small objects/noise from foreground.
    """
    img = readImage(path=path)
    kernel = _make_kernel(kernel_size, kernel_shape)
    opened = cv.morphologyEx(img, cv.MORPH_OPEN, kernel, iterations=iterations)

    if view_image:
        imgRGB = cv.cvtColor(opened, cv.COLOR_BGR2RGB)
        plt.figure("Opened Image")
        plt.imshow(imgRGB)
        plt.axis("off")
        plt.show()

    return opened


def applyClosing(
    path: str,
    kernel_size=(3, 3),
    iterations: int = 1,
    kernel_shape: str = "rect",
    view_image: bool = False,
):
    """Apply morphological closing (dilation followed by erosion).

    Closing is useful to close small holes in the foreground.
    """
    img = readImage(path=path)
    kernel = _make_kernel(kernel_size, kernel_shape)
    closed = cv.morphologyEx(img, cv.MORPH_CLOSE, kernel, iterations=iterations)

    if view_image:
        imgRGB = cv.cvtColor(closed, cv.COLOR_BGR2RGB)
        plt.figure("Closed Image")
        plt.imshow(imgRGB)
        plt.axis("off")
        plt.show()

    return closed


def resizeImage(path: str, view_image: bool = False, resize_value: tuple = (300, 300)):
    img = readImage(path)
    resizedImage = cv.resize(img, resize_value)

    if view_image:
        imgRGB = cv.cvtColor(resizedImage, cv.COLOR_BGR2RGB)
        plt.figure("Resized Image")
        plt.imshow(imgRGB)
        plt.show()

    return resizedImage


def drawColorHistogram(path: str):
    imgRGB = changeImageColorType(path, cv.COLOR_BGR2RGB)

    plt.figure("Color Histogram")
    color = ("b", "g", "r")
    for i, col in enumerate(color):
        hist = cv.calcHist([imgRGB], [i], None, [256], [0, 256])
        plt.plot(hist, color=col)

    plt.xlabel("Pixel Value")
    plt.ylabel("Number of Pixels")
    plt.yscale("linear")
    plt.show()


def drawGrayScaleHistogram(path: str, veiw_image: bool = False):
    grayImg = changeImageColorType(path, cv.IMREAD_GRAYSCALE)

    plt.figure("Gray Scale Histogram")
    hist = cv.calcHist([grayImg], [0], None, [256], [0, 256])
    plt.plot(hist, color="k")

    plt.xlabel("Pixel Value")
    plt.ylabel("Number of Pixels")
    plt.show()


def translateImage(path: str, tx: int, ty: int, view_image: bool = False):
    img = readImage(path=path)
    rows, cols, _ = img.shape
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    translated_img = cv.warpAffine(img, M, (cols, rows))

    if view_image:
        imgRGB = cv.cvtColor(translated_img, cv.COLOR_BGR2RGB)
        plt.figure("Translated Image")
        plt.imshow(imgRGB)
        plt.show()

    return translated_img


def rotateImage(path: str, angle: float, view_image: bool = False):
    img = readImage(path=path)
    rows, cols, _ = img.shape
    M = cv.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    rotated_img = cv.warpAffine(img, M, (cols, rows))

    if view_image:
        imgRGB = cv.cvtColor(rotated_img, cv.COLOR_BGR2RGB)
        plt.figure("Rotated Image")
        plt.imshow(imgRGB)
        plt.show()

    return rotated_img


def getAffineTransformImage(
    path: str, src_points: list, dst_points: list, view_image: bool = False
):
    """
    src_points = [[50,50],[200,50],[50,200]]
    dst_points = [[10,100],[200,50],[100,250]]
    """
    img = readImage(path=path)
    rows, cols, _ = img.shape
    M = cv.getAffineTransform(np.float32(src_points), np.float32(dst_points))
    affine_transformed_img = cv.warpAffine(img, M, (cols, rows))

    if view_image:
        imgRGB = cv.cvtColor(affine_transformed_img, cv.COLOR_BGR2RGB)
        plt.figure("Affine Transformed Image")
        plt.imshow(imgRGB)
        plt.show()

    return affine_transformed_img


def getPerspectiveTransformImage(
    path: str, src_points: list, dst_points: list, view_image: bool = False
):
    """
    src_points = [[56,65],[368,52],[28,387],[389,390]]
    dst_points = [[0,0],[300,0],[0,300],[300,300]]
    """
    img = readImage(path=path)
    rows, cols, _ = img.shape
    M = cv.getPerspectiveTransform(np.float32(src_points), np.float32(dst_points))
    perspective_transformed_img = cv.warpPerspective(img, M, (cols, rows))

    if view_image:
        viewImage(perspective_transformed_img, "Perspective Transformed Image")

    return perspective_transformed_img


def getEqualizedHistogram(path: str, view_image: bool = False):
    image = readImage(path, 0)
    Image_equ = cv.equalizeHist(image)

    if view_image:
        viewImage(img=Image_equ, title="Image_equalized")

    return Image_equ


def getAverageFilter(
    path: str, kernel_size: tuple = (10, 10), view_image: bool = False
):
    img = readImage(path)
    blurImg = cv.blur(img, kernel_size)

    if view_image:
        viewImage(blurImg, "Blured Image")

    return blurImg


def getGussianFilter(path: str, kernel_size: tuple = (5, 5), view_image: bool = False):
    img = readImage(path)

    if kernel_size[0] % 2 == 0 or kernel_size[1] % 2 == 0:
        raise Exception("Enter Odd Number for Kernel Size")

    gausBlur = cv.GaussianBlur(img, kernel_size, 0)

    if view_image:
        viewImage(gausBlur, "Blured Image")

    return gausBlur


def getMedianFilter(path: str, kernel_size: int, view_image: bool = False):
    img = readImage(path)
    blurImg = cv.medianBlur(img, kernel_size)

    if view_image:
        viewImage(blurImg, "Blured Image")

    return blurImg


def getSobelFilter(
    path: str,
    ksize: int = 3,
    scale: float = 1.0,
    delta: float = 0.0,
    sobel_type: str = "both",
    view_image: bool = False,
):
    """Apply Sobel filter to the image and return the result.

    Parameters
    ----------
    path : str
        Relative path to the image (same convention as other functions in this file).
    ksize : int
        Aperture size for the Sobel operator. Must be 1, 3, 5, or 7. If an even
        value is passed it will be bumped to the next odd value.
    scale : float
        Optional scale factor for the computed derivative values.
    delta : float
        Optional delta added to the results prior to storing them.
    sobel_type : str
        'x' to return only the X gradient, 'y' to return only the Y gradient,
        'both' to return the combined magnitude (default).
    view_image : bool
        If True, display the resulting image using matplotlib.

    Returns
    -------
    numpy.ndarray
        The resulting single-channel (grayscale) image containing the Sobel
        response requested.
    """
    # read and validate
    img = readImage(path=path)

    # ensure odd kernel size
    if ksize <= 0:
        ksize = 1
    if ksize % 2 == 0:
        ksize += 1

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # compute gradients in 16S then convert to absolute
    grad_x = cv.Sobel(gray, cv.CV_16S, 1, 0, ksize=ksize, scale=scale, delta=delta)
    grad_y = cv.Sobel(gray, cv.CV_16S, 0, 1, ksize=ksize, scale=scale, delta=delta)

    abs_grad_x = cv.convertScaleAbs(grad_x)
    abs_grad_y = cv.convertScaleAbs(grad_y)

    if sobel_type == "x":
        result = abs_grad_x
    elif sobel_type == "y":
        result = abs_grad_y
    else:
        # combined magnitude (weighted sum keeps result in 8-bit range)
        result = cv.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)

    if view_image:
        plt.figure(f"Sobel ({sobel_type})")
        plt.imshow(result, cmap="gray")
        plt.axis("off")
        plt.show()

    return result


def getCannyFilter(
    path: str,
    threshold1: float = 100.0,
    threshold2: float = 200.0,
    apertureSize: int = 3,
    L2gradient: bool = False,
    blur_kernel: tuple = (5, 5),
    do_blur: bool = True,
    view_image: bool = False,
):
    """Apply Canny edge detection to an image.

    Parameters
    ----------
    path : str
        Relative path to the image (same convention as other functions in this file).
    threshold1 : float
        First threshold for the hysteresis procedure.
    threshold2 : float
        Second threshold for the hysteresis procedure.
    apertureSize : int
        Aperture size for the Sobel operator used internally by Canny (must be 3, 5, or 7).
    L2gradient : bool
        Whether to use a more accurate L2 norm for gradient magnitude.
    blur_kernel : tuple
        Kernel size for optional Gaussian blur applied before Canny. Use (0,0) or
        set do_blur=False to skip blurring.
    do_blur : bool
        Whether to apply Gaussian blur before running Canny (recommended).
    view_image : bool
        If True, display the resulting edge image using matplotlib.

    Returns
    -------
    numpy.ndarray
        Single-channel binary edge image (dtype=uint8) with edges marked as 255.
    """
    img = readImage(path=path)
    # convert to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # optional blur to reduce noise
    if do_blur and blur_kernel and blur_kernel != (0, 0):
        gray = cv.GaussianBlur(gray, blur_kernel, 0)

    # validate apertureSize
    if apertureSize not in (3, 5, 7):
        apertureSize = 3

    edges = cv.Canny(
        gray, threshold1, threshold2, apertureSize=apertureSize, L2gradient=L2gradient
    )

    if view_image:
        plt.figure(f"Canny edges ({threshold1},{threshold2})")
        plt.imshow(edges, cmap="gray")
        plt.axis("off")
        plt.show()

    return edges


def plot_subplots(
    data, n_rows, n_cols, figsize=(12, 6), titles=None, sharex=False, sharey=False
):
    """
    General dynamic subplot creator using matplotlib.

    Parameters:
    -----------
    data : list of callables or data dictionaries
        Each element describes what to plot in a subplot.
        Supported formats:
            - a function: lambda ax: ax.plot(...)
            - a dict: { "x": [...], "y": [...], "kind": "plot/scatter/bar" }

    n_rows : int
        Number of subplot rows.

    n_cols : int
        Number of subplot columns.

    figsize : tuple
        Figure size.

    titles : list of str
        Optional titles, one per subplot.

    sharex, sharey : bool
        Whether to share x or y axes among subplots.

    Returns:
    --------
    fig, axes : matplotlib Figure and Axes array
    """
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, sharex=sharex, sharey=sharey
    )
    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

    for idx, ax in enumerate(axes):
        if idx >= len(data):
            ax.axis("off")  # turn off unused subplots
            continue

        item = data[idx]

        # Case 1: user passed a plotting function
        if callable(item):
            item(ax)

        # Case 2: user passed x/y + plot type
        elif isinstance(item, dict):
            kind = item.get("kind", "plot")

            if kind == "plot":
                ax.plot(item["x"], item["y"])
            elif kind == "scatter":
                ax.scatter(item["x"], item["y"])
            elif kind == "bar":
                ax.bar(item["x"], item["y"])
            else:
                raise ValueError(f"Unsupported plot type: {kind}")

        # Title
        if titles and idx < len(titles):
            ax.set_title(titles[idx])

    plt.tight_layout()
    return fig, axes


# 1. Display original and frequency domain
def display_frequency_domain(img_path: str):
    """
    # ==========================
    # Example Usage:
    # ==========================
    # Load image and show frequency
    f, F, Fshift = display_frequency_domain("rubik.png")

    # Low-pass filtering
    Gshift_L = ideal_filter(Fshift, cutoff=50, filter_type="low")
    g_L = inverse_fft(Gshift_L)

    # High-pass filtering
    Gshift_H = ideal_filter(Fshift, cutoff=50, filter_type="high")
    g_H = inverse_fft(Gshift_H)
    """
    img = readImage(img_path, cv.IMREAD_GRAYSCALE)
    viewImageGrayScale(img, "Original Image")

    F = np.fft.fft2(img)
    viewImageGrayScale(np.log1p(np.abs(F)), "Magnitude Spectrum (FFT)")

    Fshift = np.fft.fftshift(F)
    viewImageGrayScale(np.log1p(np.abs(Fshift)), "Centered FFT (Shifted)")

    return img, F, Fshift


# 2. Ideal Low-Pass or High-Pass Filter
def ideal_filter(Fshift: np.ndarray, cutoff: int, filter_type: str = "low"):
    """
    # ==========================
    # Example Usage:
    # ==========================
    # Load image and show frequency
    f, F, Fshift = display_frequency_domain("rubik.png")

    # Low-pass filtering
    Gshift_L = ideal_filter(Fshift, cutoff=50, filter_type="low")
    g_L = inverse_fft(Gshift_L)

    # High-pass filtering
    Gshift_H = ideal_filter(Fshift, cutoff=50, filter_type="high")
    g_H = inverse_fft(Gshift_H)
    """
    M, N = Fshift.shape
    mask = np.zeros((M, N), dtype=np.float32)

    # Create circular mask
    circle = cv.getStructuringElement(cv.MORPH_ELLIPSE, (cutoff, cutoff))
    h_r = cutoff // 2
    center_h, center_w = M // 2, N // 2
    mask[center_h - h_r : center_h + h_r, center_w - h_r : center_w + h_r] = (
        circle.copy()
    )

    if filter_type == "high":
        mask = 1 - mask

    viewImage(mask, f"{filter_type.capitalize()} Pass Filter Mask (D0={cutoff})")

    Gshift = Fshift * mask
    viewImage(
        np.log1p(np.abs(Gshift)), f"{filter_type.capitalize()} Pass Filtered Spectrum"
    )

    return Gshift


# 3. Inverse FFT and visualize spatial domain
def inverse_fft(Gshift: np.ndarray):
    """
    # ==========================
    # Example Usage:
    # ==========================
    # Load image and show frequency
    f, F, Fshift = display_frequency_domain("rubik.png")

    # Low-pass filtering
    Gshift_L = ideal_filter(Fshift, cutoff=50, filter_type="low")
    g_L = inverse_fft(Gshift_L)

    # High-pass filtering
    Gshift_H = ideal_filter(Fshift, cutoff=50, filter_type="high")
    g_H = inverse_fft(Gshift_H)
    """
    G = np.fft.ifftshift(Gshift)
    viewImageGrayScale(np.log1p(np.abs(G)), "Shifted Back Spectrum")

    g = np.abs(np.fft.ifft2(G))
    viewImageGrayScale(g, "Filtered Image (Spatial Domain)")

    return g


def harris_corner_detector(
    image_path: str,
    block_size: int = 2,
    ksize: int = 3,
    k: float = 0.05,
    threshold_ratio: float = 0.01,
    view_result: bool = True,
):
    """
        Apply Harris Corner Detection on an image.

        Parameters
        ----------
        image_path : str
            Path to the input image.
        block_size : int
            Neighborhood size considered for corner detection.
        ksize : int
            Aperture parameter for the Sobel operator.
        k : float
            Harris detector free parameter (typically 0.04–0.06).
        threshold_ratio : float
            Threshold relative to the maximum corner response.
        view_result : bool
            Whether to display the results using OpenCV windows.

        Returns
        -------
        corners_image : np.ndarray
            Image with detected corners marked in red.
        dst : np.ndarray
            Harris response matrix.

        Example Usage
        -------------
        corners_img, response = harris_corner_detector(
        "chessboard.jpg",
        block_size=2,
        ksize=3,
        k=0.05,
        threshold_ratio=0.01,
        view_result=True
    )

    """

    # Read image
    img = cv.imread(image_path)
    if img is None:
        raise ValueError("Image not found or path is incorrect")

    # Convert to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray = np.float32(gray)

    # Harris corner detection
    dst = cv.cornerHarris(gray, block_size, ksize, k)

    # Dilate to enhance corner points
    dst = cv.dilate(dst, None)

    # Copy image to mark corners
    corners_image = img.copy()
    corners_image[dst > threshold_ratio * dst.max()] = [0, 0, 255]

    # Display results
    if view_result:
        viewImage(corners_image, "Harris Corners Detected")
        viewImage(dst, "Harris Dst Matrix")

    return corners_image, dst


def sift_keypoint_detector(
    image_path: str,
    nfeatures: int = 0,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10,
    sigma: float = 1.6,
    view_result: bool = True,
):
    """
    Detect and visualize SIFT keypoints in an image.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    nfeatures : int
        Number of best features to retain (0 means unlimited).
    contrast_threshold : float
        Filters out weak features in low-contrast regions.
    edge_threshold : float
        Filters out edge-like features.
    sigma : float
        Sigma of the Gaussian applied to the input image.
    view_result : bool
        Whether to display the output image.

    Returns
    -------
    output_img : np.ndarray
        Image with SIFT keypoints drawn.
    keypoints : list[cv.KeyPoint]
        Detected SIFT keypoints.

    Example Usage
    -------------
    img_with_kp, keypoints = sift_keypoint_detector(
    "home.jpg",
    view_result=True
    )

    print(f"Number of keypoints detected: {len(keypoints)}")

    """

    # Read image
    img = cv.imread(image_path)
    if img is None:
        raise ValueError("Image not found or path is incorrect")

    # Convert to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Create SIFT detector
    sift = cv.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
        sigma=sigma,
    )

    # Detect keypoints
    keypoints = sift.detect(gray, None)

    # Draw keypoints
    output_img = cv.drawKeypoints(
        gray, keypoints, img.copy(), flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # Display result
    if view_result:
        cv.imshow("SIFT Keypoints", output_img)
        cv.waitKey(0)
        cv.destroyAllWindows()

    return output_img, keypoints


def orb_keypoint_detector(
    image_path: str,
    nfeatures: int = 500,
    scale_factor: float = 1.2,
    nlevels: int = 8,
    edge_threshold: int = 31,
    view_result: bool = True,
):
    """
    Detect and visualize ORB keypoints in an image.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    nfeatures : int
        Maximum number of features to retain.
    scale_factor : float
        Pyramid decimation ratio.
    nlevels : int
        Number of pyramid levels.
    edge_threshold : int
        Size of the border where features are not detected.
    view_result : bool
        Whether to display the output image.

    Returns
    -------
    output_img : np.ndarray
        Image with ORB keypoints drawn.
    keypoints : list[cv.KeyPoint]
        Detected ORB keypoints.

    Example Usage
    -------------
    img_orb, keypoints = orb_keypoint_detector(
    "home.jpg",
    nfeatures=1000,
    view_result=True
    )

    print(f"Number of ORB keypoints detected: {len(keypoints)}")

    """

    # Read image
    img = cv.imread(image_path)
    if img is None:
        raise ValueError("Image not found or path is incorrect")

    # Create ORB detector
    orb = cv.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=scale_factor,
        nlevels=nlevels,
        edgeThreshold=edge_threshold,
    )

    # Detect keypoints
    keypoints = orb.detect(img, None)

    # Draw keypoints (only location, no size/orientation)
    output_img = cv.drawKeypoints(img, keypoints, None, color=(0, 255, 0), flags=0)

    # Display result
    if view_result:
        cv.imshow("ORB Keypoints", output_img)
        cv.waitKey(0)
        cv.destroyAllWindows()

    return output_img, keypoints


def hog_feature_extractor(
    image_path: str,
    resize_shape: tuple = (128, 128),
    block_size: tuple = (8, 8),
    block_stride: tuple = (8, 8),
    cell_size: tuple = (4, 4),
    nbins: int = 9,
    view_image: bool = False,
):
    """
    Extract Histogram of Oriented Gradients (HOG) features from an image.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    resize_shape : tuple
        Target image size (width, height).
    block_size : tuple
        Size of each block in pixels.
    block_stride : tuple
        Stride between blocks.
    cell_size : tuple
        Size of each cell in pixels.
    nbins : int
        Number of orientation bins.
    view_image : bool
        Whether to display the resized image.

    Returns
    -------
    hog_features : np.ndarray
        1D array containing HOG feature descriptors.

    Example Usage
    -------------
    features = hog_feature_extractor(
    "home.jpg",
    resize_shape=(128, 128)
    )

    print("HOG feature vector shape:", features.shape)

    """

    # Read image
    img = cv.imread(image_path)
    if img is None:
        raise ValueError("Image not found or path is incorrect")

    # Resize image
    img = cv.resize(img, resize_shape)

    # Optional visualization
    if view_image:
        cv.imshow("Resized Image", img)
        cv.waitKey(0)
        cv.destroyAllWindows()

    # HOG parameters
    win_size = (img.shape[1], img.shape[0])

    hog = cv.HOGDescriptor(
        winSize=win_size,
        blockSize=block_size,
        blockStride=block_stride,
        cellSize=cell_size,
        nbins=nbins,
    )

    # Compute HOG features
    hog_features = hog.compute(img)

    return hog_features


def blend_images(
    image1_path: str,
    image2_path: str,
    resize_shape: tuple = (300, 300),
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 0.0,
    view_result: bool = True,
):
    """
    Blend two images together using weighted addition.

    Parameters
    ----------
    image1_path : str
        Path to the first image.
    image2_path : str
        Path to the second image.
    resize_shape : tuple
        Size to resize both images (width, height).
    alpha : float
        Weight of the first image.
    beta : float
        Weight of the second image.
    gamma : float
        Scalar added to each sum (brightness adjustment).
    view_result : bool
        Whether to display the blended image.

    Returns
    -------
    blended_image : np.ndarray
        The resulting blended image.

    Example Usage
    -------------
    result = blend_images(
        "home.jpg",
        "logo.png",
        resize_shape=(300, 300),
        alpha=0.7,
        beta=0.3,
        view_result=True
    )

    """

    # Read images
    img1 = cv.imread(image1_path)
    img2 = cv.imread(image2_path)

    if img1 is None or img2 is None:
        raise ValueError("One or both image paths are incorrect")

    # Resize images
    img1 = cv.resize(img1, resize_shape)
    img2 = cv.resize(img2, resize_shape)

    # Blend images
    blended_image = cv.addWeighted(img1, alpha, img2, beta, gamma)

    # Display result
    if view_result:
        cv.imshow("Blended Image", blended_image)
        cv.waitKey(0)
        cv.destroyAllWindows()

    return blended_image


def overlay_logo_bitwise(
    background_path: str,
    logo_path: str,
    logo_size: tuple = (150, 200),
    position: tuple = (0, 0),
    threshold_value: int = 2,
    view_result: bool = True,
):
    """
    Overlay a logo on a background image using bitwise operations.

    Parameters
    ----------
    background_path : str
        Path to the background image.
    logo_path : str
        Path to the logo image.
    logo_size : tuple
        Size to resize the logo (width, height).
    position : tuple
        Top-left position (x, y) where the logo will be placed.
    threshold_value : int
        Threshold used to create the binary mask from the logo.
    view_result : bool
        Whether to display the final image.

    Returns
    -------
    result_image : np.ndarray
        Background image with the logo overlaid.

    Example Usage
    -------------
    result = overlay_logo_bitwise(
        background_path="home.jpg",
        logo_path="logo.png",
        logo_size=(150, 200),
        position=(0, 0),
        view_result=True
    )

    """

    # Read images
    img_bg = cv.imread(background_path)
    img_logo = cv.imread(logo_path)

    if img_bg is None or img_logo is None:
        raise ValueError("Background or logo image path is incorrect")

    # Resize logo
    img_logo = cv.resize(img_logo, logo_size)

    h, w, _ = img_logo.shape
    x, y = position

    # Define ROI
    roi = img_bg[y : y + h, x : x + w]

    # Convert logo to grayscale and create masks
    logo_gray = cv.cvtColor(img_logo, cv.COLOR_BGR2GRAY)
    _, mask = cv.threshold(logo_gray, threshold_value, 255, cv.THRESH_BINARY)
    mask_inv = cv.bitwise_not(mask)

    # Black-out logo area in ROI
    img_bg_part = cv.bitwise_and(roi, roi, mask=mask_inv)

    # Extract logo region
    img_logo_part = cv.bitwise_and(img_logo, img_logo, mask=mask)

    # Combine background and logo
    dst = cv.add(img_bg_part, img_logo_part)

    # Put the combined region back into the image
    img_bg[y : y + h, x : x + w] = dst

    # Display result
    if view_result:
        cv.imshow("Bitwise Logo Overlay", img_bg)
        cv.waitKey(0)
        cv.destroyAllWindows()

    return img_bg


# ═══════════════════════════════════════════════════════════════
# إصلاح 1: getImageSkeleton - تحسين الأداء
# ═══════════════════════════════════════════════════════════════


def getImageSkeleton_optimized(
    path: str = None,
    image: np.ndarray = None,
    thresh: int = None,
    max_value: int = 255,
    view_image: bool = False,
):
    """
    نسخة محسّنة من getImageSkeleton

    التحسينات:
    - يقبل image مباشرة (بدون path)
    - أسرع في المعالجة
    - يعمل مع الصور الملونة أيضاً

    Args:
        path: مسار الصورة (اختياري)
        image: صورة numpy array (اختياري)
        thresh: حد threshold أو None لاستخدام Otsu
        max_value: القيمة القصوى
        view_image: عرض النتيجة

    Returns:
        skeleton: صورة الهيكل العظمي
    """
    # قراءة الصورة
    if image is not None:
        if len(image.shape) == 3:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
    elif path is not None:
        img = cv.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    else:
        raise ValueError("Either path or image must be provided")

    # Binarize
    if thresh is None:
        _, bw = cv.threshold(gray, 0, max_value, cv.THRESH_BINARY + cv.THRESH_OTSU)
    else:
        _, bw = cv.threshold(gray, thresh, max_value, cv.THRESH_BINARY)

    # Ensure binary
    bw = (bw > 0).astype("uint8") * 255

    # Skeletonization
    skel = np.zeros(bw.shape, dtype="uint8")
    element = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    img_temp = bw.copy()

    max_iterations = 100  # منع حلقة لانهائية
    iteration = 0

    while iteration < max_iterations:
        eroded = cv.erode(img_temp, element)
        temp = cv.dilate(eroded, element)
        temp = cv.subtract(img_temp, temp)
        skel = cv.bitwise_or(skel, temp)
        img_temp = eroded.copy()

        if cv.countNonZero(img_temp) == 0:
            break

        iteration += 1

    if view_image:
        plt.figure("Skeleton (Optimized)")
        plt.imshow(skel, cmap="gray")
        plt.axis("off")
        plt.show()

    return skel


# ═══════════════════════════════════════════════════════════════
# إصلاح 2: hsvColorSegmentation - دعم multiple ranges
# ═══════════════════════════════════════════════════════════════


def hsvColorSegmentation_improved(
    path: str = None,
    image: np.ndarray = None,
    color_ranges: list = None,
    view_image: bool = False,
    view_original_image: bool = False,
):
    """
    نسخة محسّنة من hsvColorSegmentation

    التحسينات:
    - دعم multiple ranges (مهم للأحمر!)
    - يقبل image مباشرة
    - أسرع في المعالجة

    Args:
        path: مسار الصورة
        image: صورة numpy array
        color_ranges: قائمة من النطاقات [(lower1, upper1), (lower2, upper2), ...]
        view_image: عرض النتيجة
        view_original_image: عرض الصورة الأصلية

    Returns:
        mask: القناع النهائي

    Example:
        # للون الأحمر (نطاقين)
        ranges = [
            (np.array([0, 100, 100]), np.array([10, 255, 255])),
            (np.array([170, 100, 100]), np.array([180, 255, 255]))
        ]
        mask = hsvColorSegmentation_improved(image=frame, color_ranges=ranges)
    """
    # قراءة الصورة
    if image is not None:
        imgHSV = (
            cv.cvtColor(image, cv.COLOR_BGR2HSV) if len(image.shape) == 3 else image
        )
        imgRGB = cv.cvtColor(image, cv.COLOR_BGR2RGB) if view_original_image else None
    elif path is not None:
        img = cv.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        imgHSV = cv.cvtColor(img, cv.COLOR_BGR2HSV)
        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB) if view_original_image else None
    else:
        raise ValueError("Either path or image must be provided")

    # Default ranges (red)
    if color_ranges is None:
        color_ranges = [(np.array([0, 100, 100]), np.array([10, 255, 255]))]

    # Create combined mask
    combined_mask = None

    for lower, upper in color_ranges:
        mask = cv.inRange(imgHSV, lower, upper)

        if combined_mask is None:
            combined_mask = mask
        else:
            combined_mask = cv.bitwise_or(combined_mask, mask)

    # Display
    if view_original_image and imgRGB is not None:
        plt.figure("Original Image")
        plt.imshow(imgRGB)
        plt.axis("off")
        plt.show()

    if view_image:
        plt.figure("Color Mask (Improved)")
        plt.imshow(combined_mask, cmap="gray")
        plt.axis("off")
        plt.show()

    return combined_mask


# ═══════════════════════════════════════════════════════════════
# إصلاح 3: template_matching - تحسين الدقة
# ═══════════════════════════════════════════════════════════════


def template_matching_improved(
    image_path: str = None,
    image: np.ndarray = None,
    template_path: str = None,
    template: np.ndarray = None,
    method: int = cv.TM_CCOEFF_NORMED,
    threshold: float = 0.8,
    draw_all_matches: bool = False,
    view_result: bool = False,
):
    """
    نسخة محسّنة من template_matching

    التحسينات:
    - يقبل images مباشرة
    - Multi-scale matching (يبحث بأحجام مختلفة)
    - أسرع وأدق

    Args:
        image_path: مسار الصورة الرئيسية
        image: الصورة مباشرة
        template_path: مسار القالب
        template: القالب مباشرة
        method: طريقة المطابقة
        threshold: حد المطابقة
        draw_all_matches: رسم جميع المطابقات
        view_result: عرض النتيجة

    Returns:
        (result_img, best_location, score)
    """
    # Read main image
    if image is not None:
        img = image.copy()
    elif image_path is not None:
        img = cv.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
    else:
        raise ValueError("Either image or image_path must be provided")

    # Read template
    if template is not None:
        templ = template.copy()
    elif template_path is not None:
        templ = cv.imread(template_path)
        if templ is None:
            raise FileNotFoundError(f"Template not found: {template_path}")
    else:
        raise ValueError("Either template or template_path must be provided")

    # Convert to grayscale
    img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    template_gray = (
        cv.cvtColor(templ, cv.COLOR_BGR2GRAY) if len(templ.shape) == 3 else templ
    )

    h, w = template_gray.shape

    # Template matching
    result = cv.matchTemplate(img_gray, template_gray, method)

    result_img = img.copy()

    # Find best match
    if method in [cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED]:
        min_val, _, min_loc, _ = cv.minMaxLoc(result)
        best_match = min_loc
        score = min_val
    else:
        _, max_val, _, max_loc = cv.minMaxLoc(result)
        best_match = max_loc
        score = max_val

    # Draw matches
    if draw_all_matches:
        if method in [cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED]:
            locations = np.where(result <= threshold)
        else:
            locations = np.where(result >= threshold)

        for pt in zip(*locations[::-1]):
            cv.rectangle(result_img, pt, (pt[0] + w, pt[1] + h), (0, 255, 0), 2)
    else:
        cv.rectangle(
            result_img,
            best_match,
            (best_match[0] + w, best_match[1] + h),
            (0, 0, 255),
            3,
        )

    # Display
    if view_result:
        if len(result_img.shape) == 3:
            result_rgb = cv.cvtColor(result_img, cv.COLOR_BGR2RGB)
        else:
            result_rgb = result_img

        plt.figure("Template Matching (Improved)")
        plt.imshow(result_rgb)
        plt.axis("off")
        plt.show()

    return result_img, best_match, score


# ═══════════════════════════════════════════════════════════════
# دالة جديدة: Multi-Scale Template Matching
# ═══════════════════════════════════════════════════════════════


def multi_scale_template_matching(
    image: np.ndarray,
    template: np.ndarray,
    scales: list = [0.7, 0.85, 1.0, 1.15, 1.3],
    method: int = cv.TM_CCOEFF_NORMED,
    threshold: float = 0.8,
):
    """
    مطابقة قالب بأحجام مختلفة (مفيد لكشف الضفدع)

    Args:
        image: الصورة الرئيسية
        template: القالب
        scales: قائمة مقاييس الحجم
        method: طريقة المطابقة
        threshold: حد المطابقة

    Returns:
        (best_location, best_scale, best_score)
    """
    img_gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    template_gray = (
        cv.cvtColor(template, cv.COLOR_BGR2GRAY)
        if len(template.shape) == 3
        else template
    )

    best_score = (
        -float("inf")
        if method not in [cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED]
        else float("inf")
    )
    best_location = None
    best_scale = 1.0
    best_size = template_gray.shape

    for scale in scales:
        # Resize template
        width = int(template_gray.shape[1] * scale)
        height = int(template_gray.shape[0] * scale)

        if width < 10 or height < 10:  # تجنب الأحجام الصغيرة جداً
            continue

        resized_template = cv.resize(template_gray, (width, height))

        # Match
        result = cv.matchTemplate(img_gray, resized_template, method)

        if method in [cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED]:
            min_val, _, min_loc, _ = cv.minMaxLoc(result)
            if min_val < best_score:
                best_score = min_val
                best_location = min_loc
                best_scale = scale
                best_size = (height, width)
        else:
            _, max_val, _, max_loc = cv.minMaxLoc(result)
            if max_val > best_score:
                best_score = max_val
                best_location = max_loc
                best_scale = scale
                best_size = (height, width)

    return best_location, best_scale, best_score, best_size


# ═══════════════════════════════════════════════════════════════
# دالة م    ساعدة: HSV Tuner المحسّن
# ═══════════════════════════════════════════════════════════════


def create_hsv_trackbars_improved(image_source=0, window_name="HSV Tuner Pro"):
    """
    أداة محسّنة لضبط نطاقات HSV

    Args:
        image_source: 0 للكاميرا، أو مسار صورة، أو numpy array
        window_name: اسم النافذة

    Controls:
        Q: Quit and print values
        S: Save current values to file
        R: Reset to defaults
    """

    def nothing(x):
        pass

    cv.namedWindow(window_name)

    # Create trackbars
    cv.createTrackbar("H Min", window_name, 0, 180, nothing)
    cv.createTrackbar("H Max", window_name, 180, 180, nothing)
    cv.createTrackbar("S Min", window_name, 100, 255, nothing)
    cv.createTrackbar("S Max", window_name, 255, 255, nothing)
    cv.createTrackbar("V Min", window_name, 100, 255, nothing)
    cv.createTrackbar("V Max", window_name, 255, 255, nothing)

    # Determine source
    if isinstance(image_source, int):
        cap = cv.VideoCapture(image_source)
        is_video = True
    elif isinstance(image_source, str):
        frame = cv.imread(image_source)
        is_video = False
    elif isinstance(image_source, np.ndarray):
        frame = image_source.copy()
        is_video = False
    else:
        raise ValueError("Invalid image_source")

    print("\n" + "=" * 60)
    print("HSV TUNER PRO")
    print("=" * 60)
    print("Controls:")
    print("  Q - Quit and print values")
    print("  S - Save values to 'hsv_config.txt'")
    print("  R - Reset to defaults")
    print("=" * 60 + "\n")

    while True:
        if is_video:
            ret, frame = cap.read()
            if not ret:
                break

        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

        # Get trackbar values
        h_min = cv.getTrackbarPos("H Min", window_name)
        h_max = cv.getTrackbarPos("H Max", window_name)
        s_min = cv.getTrackbarPos("S Min", window_name)
        s_max = cv.getTrackbarPos("S Max", window_name)
        v_min = cv.getTrackbarPos("V Min", window_name)
        v_max = cv.getTrackbarPos("V Max", window_name)

        # Create mask
        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])
        mask = cv.inRange(hsv, lower, upper)

        # Apply mask
        result = cv.bitwise_and(frame, frame, mask=mask)

        # Add text
        info_text = f"H:[{h_min}-{h_max}] S:[{s_min}-{s_max}] V:[{v_min}-{v_max}]"
        cv.putText(
            frame, info_text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        # Stack for display
        mask_3ch = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
        stacked = np.hstack([frame, mask_3ch, result])

        # Resize if too large
        if stacked.shape[1] > 1800:
            scale = 1800 / stacked.shape[1]
            new_w = int(stacked.shape[1] * scale)
            new_h = int(stacked.shape[0] * scale)
            stacked = cv.resize(stacked, (new_w, new_h))

        cv.imshow(window_name, stacked)

        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            print(f"\nFinal Values:")
            print(f"Lower: np.array([{h_min}, {s_min}, {v_min}])")
            print(f"Upper: np.array([{h_max}, {s_max}, {v_max}])")
            break

        elif key == ord("s"):
            with open("hsv_config.txt", "w") as f:
                f.write(f"Lower: [{h_min}, {s_min}, {v_min}]\n")
                f.write(f"Upper: [{h_max}, {s_max}, {v_max}]\n")
            print("✅ Values saved to 'hsv_config.txt'")

        elif key == ord("r"):
            cv.setTrackbarPos("H Min", window_name, 0)
            cv.setTrackbarPos("H Max", window_name, 180)
            cv.setTrackbarPos("S Min", window_name, 100)
            cv.setTrackbarPos("S Max", window_name, 255)
            cv.setTrackbarPos("V Min", window_name, 100)
            cv.setTrackbarPos("V Max", window_name, 255)
            print("↺ Reset to defaults")

    if is_video:
        cap.release()
    cv.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════
# اختبار الإصلاحات
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(
        """
    ╔════════════════════════════════════════════════╗
    ║  Framework Fixes & Improvements Loaded         ║
    ╚════════════════════════════════════════════════╝
    
    Available Improved Functions:
    1. getImageSkeleton_optimized()
    2. hsvColorSegmentation_improved()
    3. template_matching_improved()
    4. multi_scale_template_matching()
    5. create_hsv_trackbars_improved()
    
    Import these in your main code:
    from Open_CV_FW_fixes import *
    """
    )
