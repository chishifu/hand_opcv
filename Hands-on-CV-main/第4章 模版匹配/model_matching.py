# utils 為之前已經編寫的函數包 (裡面有 plot_image 函數)
from utils import *
import cv2
from matplotlib import pyplot as plt
import numpy as np


# 1. 計算互相關 (數學核心：算出每一格的相似度分數)
def CCORR(img, temp):
    # 取得模板和影像的寬(w, W)與高(h, H)
    w, h = temp.shape[::-1]
    W, H = img.shape[::-1]
    img = np.array(img, dtype='float')
    temp = np.array(temp, dtype='float')

    # 建立一個用來儲存分數的空矩陣
    res = np.zeros((W - w + 1, H - h + 1))

    # 利用雙層迴圈計算互相關 (滑動窗口的概念)
    for i in range(W - w + 1):
        for j in range(H - h + 1):
            # 將模板與影像對應區域相乘後加總，分數越高代表越像
            res[i, j] = np.sum(temp * img[j:j + h, i:i + w])
    return res


# 2. 構建單目標匹配類 (將功能包裝起來方便使用)
class temp_match_single():
    def __init__(self, img, temp):
        self.img = img
        self.temp = temp

    def match(self):
        # 輸入影像與模板轉換為灰階
        img_gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        temp_gray = cv2.cvtColor(self.temp, cv2.COLOR_BGR2GRAY)
        w, h = temp_gray.shape[::-1]

        # 計算互相關分數矩陣
        res = CCORR(img_gray, temp_gray)

        # 找到互相關值最大（分數最高、最像）的位置
        loc = np.where(res == np.max(res))

        # 注意：這裡稍微幫您優化了寫法，避免 NumPy 報錯
        top_left = [int(loc[0][0]), int(loc[1][0])]
        bottom_right = (top_left[0] + w, top_left[1] + h)

        # 將其框出 (畫上白色的框框)
        cv2.rectangle(self.img, tuple(top_left), bottom_right, (255, 255, 255), 2)

        # 顯示最終結果
        plot_image(self.img[:, :, ::-1], 'Matching Result by CCORR')


# ==========================================
# 3. 實際執行區塊
# ==========================================
if __name__ == '__main__':
    # 匯入一幅影像和一個模板
    img = cv2.imread('lena_tri.jpg')
    template = cv2.imread('lena_small.png')

    if img is None or template is None:
        print("找不到圖片！請確認 lena_tri.jpg 和 lena_small.png 是否在同一個資料夾。")
    else:
        # 實例化類別
        test = temp_match_single(img, template)

        # 顯示模板與原圖
        plot_image(test.temp[:, :, ::-1], 'Template Image')
        plot_image(test.img[:, :, ::-1], 'Target Image')

        # ⚠️ 書上的程式碼漏了這最重要的一行！必須呼叫 match() 才會開始計算並畫框
        print("開始進行模板匹配，請稍候... (這可能需要幾秒鐘)")
        test.match()