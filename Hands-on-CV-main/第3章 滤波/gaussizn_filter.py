import cv2

img = cv2.imread('lenaface.jpg')

# 高斯濾波
# 參數 1: 圖片
# 參數 2: Kernel 大小 (必須是奇數，如 3x3, 5x5)
# 參數 3: Sigma (X方向標準差)。設為 0 代表讓程式根據 Kernel 大小自己算。
gaussian = cv2.GaussianBlur(img, (5, 5), 0)

cv2.imshow('Gaussian Blur', gaussian)
cv2.waitKey(0)