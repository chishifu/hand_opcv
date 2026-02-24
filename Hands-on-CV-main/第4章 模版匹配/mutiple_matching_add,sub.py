from utils import *
import cv2
from matplotlib import pyplot as plt
import numpy as np


# ==========================================
# 1. 快速選擇演算法：用來尋找數列中第 k 大的值
# ==========================================
def findKth(s, k):
    return findKth_c(s, 0, len(s) - 1, k)


def findKth_c(s, low, high, k):
    m = partition(s, low, high)
    if m == len(s) - k:
        return s[m]
    elif m < len(s) - k:
        return findKth_c(s, m + 1, high, k)
    else:
        return findKth_c(s, low, m - 1, k)


def partition(s, low, high):
    pivot, j = s[low], low
    for i in range(low + 1, high + 1):
        if s[i] <= pivot:
            j += 1
            s[i], s[j] = s[j], s[i]
    s[j], s[low] = s[low], s[j]
    return j


# ==========================================
# 2. 構建多目標模板匹配類別
# ==========================================
class temp_match_multi():
    def __init__(self, img, temp, k=50):
        self.img = img.copy()  # 複製一份，避免改到原圖
        self.temp = temp
        # 定義需要匹配的子圖個數 (例如找前 50 個最像的)
        self.k = k

    def match(self):
        # 輸入模板圖像和目標圖像轉灰階
        temp = cv2.cvtColor(self.temp, cv2.COLOR_BGR2GRAY)
        img_gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)

        w, h = temp.shape[::-1]

        # 使用 OpenCV 內建函數進行歸一化互相關
        method = eval('cv2.TM_CCORR_NORMED')
        res = cv2.matchTemplate(img_gray, temp, method)

        # 將二維的結果矩陣壓平變成一維串列，方便找第 k 大的值
        temp_list = list(np.array(res).flatten())

        # 尋找 res 中第 k 大的值作為「及格線 (threshold)」
        threshold = findKth(temp_list, self.k + 1)
        print('設定的閾值為:', threshold)

        # 找出所有大於等於閾值的位置
        loc = np.where(res >= threshold)

        # 將找到的子圖全部框選出來
        # zip(*loc[::-1]) 是一種將 (y座標陣列, x座標陣列) 轉換為 (x, y) 座標對的巧妙寫法
        for pt in zip(*loc[::-1]):
            cv2.rectangle(self.img, pt, (pt[0] + w, pt[1] + h), (255, 255, 255), 2)

        # 迴圈結束後，一次把畫滿框框的圖顯示出來
        plt.imshow(self.img[:, :, ::-1])
        plt.xticks([]), plt.yticks([])
        plt.title(f'Found Top {self.k} Matches')
        plt.show()


# ==========================================
# 3. 實際執行區塊
# ==========================================
if __name__ == '__main__':
    img = cv2.imread('img.png')
    template = cv2.imread('temp.png')

    if img is None or template is None:
        print("找不到圖片！")
    else:
        # ⭐ 關鍵修改：在這裡把彩色模板變暗！
        # 因為這時候 template 還是彩色圖，所以使用 (50, 50, 50, 0) 完全正確！
        template[0:107, 0:186] = cv2.subtract(template[0:107, 0:186], (50, 50, 50, 0))

        # 將變暗後的模板丟進類別
        test_multi = temp_match_multi(img, template, k=50)

        # 這樣畫出來的圖，您就能親眼確認它是不是真的變暗了！
        plot_image(test_multi.temp[:, :, ::-1], 'Template Image (Darkened)')
        plot_image(test_multi.img[:, :, ::-1], 'Target Image')

        print("開始進行多目標匹配...")
        test_multi.match()