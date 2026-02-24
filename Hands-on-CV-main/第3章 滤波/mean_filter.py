import cv2
import numpy as np

# 讀取圖片
img = cv2.imread('lenaface.jpg')

# 使用均值濾波
# (3, 3) 代表 Kernel 的大小，越大畫面越糊
blur_img = cv2.blur(img, (15, 15))

cv2.imshow('Original', img)
cv2.imshow('Mean Filter', blur_img)
cv2.waitKey(0)
cv2.destroyAllWindows()