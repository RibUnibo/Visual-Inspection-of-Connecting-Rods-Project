"""
https://stackoverflow.com/questions/11294859/how-to-define-the-markers-for-watershed-in-opencv
"""

import sys
import cv2
import numpy
from scipy.ndimage import label
import matplotlib.pyplot as plt

def segment_on_dt(a, img):
    border = cv2.dilate(img, None, iterations=5)
    border = border - cv2.erode(border, None)

    dt = cv2.distanceTransform(img, 2, 3)
    dt = ((dt - dt.min()) / (dt.max() - dt.min()) * 255).astype(numpy.uint8)
    
    _, dt = cv2.threshold(dt, 180, 255, cv2.THRESH_BINARY)
    
    lbl, ncc = label(dt)
    lbl = lbl * (255 / (ncc + 1))
    # Completing the markers now. 
    lbl[border == 255] = 255

    lbl = lbl.astype(numpy.int32)
    cv2.watershed(a, lbl)

    lbl[lbl == -1] = 0
    lbl = lbl.astype(numpy.uint8)
    return 255 - lbl


# img = cv2.imread(r"Task_2\Touching_bielles\pills.jpg")
img = cv2.imread(r'ispezione-bielle-immagini\TESI51.BMP')

# Pre-processing.
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, img_bin = cv2.threshold(img_gray, 0, 255,cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

thresh = img_bin.copy()
# Usiamo RETR_CCOMP per avere la gerarchia a due livelli
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

# Creiamo una copia per non sporcare l'immagine originale
thresh_filled = thresh.copy()

if hierarchy is not None:
    # Iteriamo su tutti i contorni trovati e le rispettive gerarchie
    for i, cnt in enumerate(contours):
        # hierarchy[0][i][3] è l'indice del "Genitore". 
        # Se è diverso da -1, significa che questo contorno è racchiuso dentro un altro (è un foro)
        if hierarchy[0][i][3] != -1: 
            # Disegniamo il foro riempiendolo di bianco (thickness=-1)
            cv2.drawContours(thresh_filled, [cnt], 0, 255, -1)

# img_bin = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN,
#         numpy.ones((3, 3), dtype=int))

img_bin = cv2.morphologyEx(thresh_filled, cv2.MORPH_OPEN, numpy.ones((3, 3), dtype=int))

result = segment_on_dt(img, img_bin)
plt.imshow(result, cmap='gray')
plt.show()

# cv2.imwrite(sys.argv[2], result)

result[result != 255] = 0
result = cv2.dilate(result, None)
img[result == 255] = (0, 0, 255)
# cv2.imwrite(sys.argv[3], img)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb, cmap='gray')
plt.show()