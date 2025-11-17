import cv2
import numpy as np
import os
def extract_lines_from_page(image_path, output_dir, writer_name):
    img=cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    _, binary=cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    proj=np.sum(binary, axis=1)
    in_line=False
    start_y=0
    line_count=0
    for y, value in enumerate(proj):
        if value > 0 and not in_line:
            start_y=y
            in_line=True
        elif value == 0 and in_line:
            line_img=img[start_y:y, :]
            coords=cv2.findNonZero(255-line_img)
            if coords is not None:
                x, y, w, h=cv2.boundingRect(coords)
                line_img=line_img[y:y+h, x:x+w]
            output_path=os.path.join(output_dir, writer_name, f"{line_count+1:04d}-1-0.jpg")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, line_img)
            
            in_line=False
            line_count+=1
extract_lines_from_page("doc\doc1.jpg", "dataset2", "writer_001")
extract_lines_from_page("doc\doc3.jpg", "dataset2", "writer_002")