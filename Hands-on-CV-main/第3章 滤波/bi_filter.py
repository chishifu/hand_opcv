import cv2

img = cv2.imread('lenaface.jpg')

# 雙邊濾波
# 參數 1: 圖片
# 參數 2 (d): 濾波時考慮的鄰域直徑 (建議設 9，太大會很慢)
# 參數 3 (sigmaColor): 顏色的標準差。這個值越大，代表「容忍度越高」，
#                      即使顏色差比較多，也會被算進去平均 (導致邊緣變糊)。
# 參數 4 (sigmaSpace): 空間的標準差。跟高斯濾波的 sigma 一樣 (距離多遠要算)。

bilateral = cv2.bilateralFilter(img, 9, 75, 75)

cv2.imshow('Bilateral (Beauty Mode)', bilateral)
cv2.waitKey(0)