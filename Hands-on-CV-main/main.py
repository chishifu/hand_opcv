import cv2
import numpy as np
import matplotlib.pyplot as plt
from utils import conv_2d

img = cv2.imread('lena.jpeg')
if img is None:
    print("找不到圖片，請確認 lena.jpeg 在同一個資料夾")
else:
    # 增加 size 到 51，讓模糊感更噴發
    size = 15
    k2 = np.ones((size, size), dtype=np.float32) / (size * size)

    conv = conv_2d(img, k2)

    # 執行卷積並顯示
    conv.plot_conv()
    plt.show()  # 確保視窗有彈出來