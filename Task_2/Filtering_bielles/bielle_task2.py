import cv2
import numpy as np
import matplotlib.pyplot as plt 
import glob
import math
import os

def filtering_function(gray_image):
    image_blur = cv2.medianBlur(gray_image, 5)
    
    denoised_image = cv2.bilateralFilter(image_blur, 7, 35, 35)
    return denoised_image

def find_and_classify_objects(gray_img, thresh):
    """ 
    1 - Esegue il thresholding 
    2 - Gestisce rumore salt and pepper
    3 - Gestisce Rondelle e Viti
    4 - Classifica le bielle A e B
    """
    _, thresh = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    kernel = np.ones((5, 5), np.uint8)
    thresh_clean= cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours, hierarchy = cv2.findContours(thresh_clean, cv2.RETR_CCOMP, cv2.APPROX_SIMPLE)
    
    found_objects = []
    
    if hierarchy is not None:
        hier = hierarchy[0]  # Get the first (and only) hierarchy array
        print(hier)
        for i in range(len(contours)):  # itera nei contorni trovati
            if hier[i][3] == -1:  # Parent contour nel caso sia verificato
                if cv2.contourArea(contours[i]) > 500:
                    
                    rect = cv2.minAreaRect(contours[i])
                    (w_rect, h_rect) = rect[1]
                    if min(w_rect, h_rect) == 0: continue
                    
                    aspect_ratio = max(w_rect, h_rect) / min(w_rect, h_rect)
                    
                    """Ci aspettiamo che per la rondella il valore di aspect_ratio sia intorno a 1.0, """
                    
                    if aspect_ratio < 1.5:
                        continue
                    
                    # Analisi fori
                    holes_data = []
                    holes = 0
                    child = hier[i][2]
                    
                    while child != -1:
                        if cv2.contourArea(contours[child]) > 50:
                            holes += 1
                            (x, y), radius = cv2.minEnclosingCircle(contours[child])
                            holes_data.append({
                                "center": (x, y),
                                "diameter": radius * 2
                            })
                            child = hier[child][0]
                    
                    if holes == 2:
                        lable_type = "B"
                    elif holes == 1:
                        lable_type = "A"
                    else:
                        continue
                    
                    found_objects.append({
                        "contour": contours[i],
                        "type": lable_type,
                        "holes_data": holes_data
                    })
                    
    return found_objects, thresh_clean


img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   
filtered_img = filtering_function(gray)
found_objects, thresh_clean = find_and_classify_objects(filtered_img, gray)

plt.imshow(thresh_clean, cmap='gray')

            
            