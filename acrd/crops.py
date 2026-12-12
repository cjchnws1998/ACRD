"""Recreate saved detector word crops from official source images."""
def crop_features(image, coords):
    import cv2
    import numpy as np

    # The detector orders four points top-left, top-right, bottom-right, bottom-left.
    quad = np.asarray(coords, dtype=np.float32)
    tl, tr, br, bl = quad
    width = float(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl)))
    height = float(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr)))
    if width <= 0 or height <= 0:
        raise ValueError(f'Degenerate crop: {coords}')
    w, h = max(2, round(width)), max(2, round(height))
    target = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad,target), (w,h),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if height > 1.5 * width:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return crop, dict(aspect_ratio=width/height, blur_laplacian=float(cv2.Laplacian(gray,cv2.CV_64F).var()),
                      contrast_std=float(gray.std()))