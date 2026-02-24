from utils import *
import cv2
from matplotlib import pyplot as plt
import numpy as np


# ==========================================
# 1. 快速選擇演算法 (維持不變)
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
# 2. 構建多目標模板匹配類別 (維持原本的多目標邏輯)
# ==========================================
class temp_match_multi():
    def __init__(self, img, temp, k=50):
        self.img = img.copy()
        self.temp = temp
        self.k = k

    def match(self):
        temp = cv2.cvtColor(self.temp, cv2.COLOR_BGR2GRAY)
        img_gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)

        w, h = temp.shape[::-1]

        method = eval('cv2.TM_CCORR_NORMED')
        res = cv2.matchTemplate(img_gray, temp, method)

        temp_list = list(np.array(res).flatten())
        threshold = findKth(temp_list, self.k + 1)

        # 這裡印出閾值，您可以觀察一下，匹配失敗時這個分數通常會掉得非常低！
        print(f'設定的閾值為: {threshold:.3f}')

        loc = np.where(res >= threshold)

        for pt in zip(*loc[::-1]):
            cv2.rectangle(self.img, pt, (pt[0] + w, pt[1] + h), (255, 0, 0), 2)  # 改成紅框比較明顯

        plt.figure(figsize=(10, 8))
        plt.imshow(self.img[:, :, ::-1])
        plt.xticks([]), plt.yticks([])
        plt.title(f'Failed Match? Top {self.k} (Wrong Scale)')
        plt.show()


# ==========================================
# 3. 實際執行區塊 (搞破壞的重頭戲！)
# ==========================================
if __name__ == '__main__':
    img = cv2.imread('img.png')
    template = cv2.imread('temp.png')

    if img is None or template is None:
        print("找不到圖片！請確認 img.png 和 temp.png 是否在同一個資料夾。")
    else:
        # =========================================================
        # ⭐ 搞破壞區塊：刻意改變模板的大小
        # =========================================================

        # 設定您想破壞的比例，您可以自由改成 0.75 或 1.5
        scale_factor = 1.5

        # 計算新的寬高 (必須轉成整數 int，因為像素沒有小數點)
        new_width = int(template.shape[1] * scale_factor)
        new_height = int(template.shape[0] * scale_factor)

        # 使用 cv2.resize 改變模板大小
        bad_template = cv2.resize(template, (new_width, new_height))

        print(f"原始模板大小: 寬 {template.shape[1]}, 高 {template.shape[0]}")
        print(f"搞破壞後的模板大小: 寬 {new_width}, 高 {new_height}")
        # =========================================================

        # 把尺寸不對的 bad_template 丟進原本的多目標程式
        test_multi = temp_match_multi(img, bad_template, k=50)

        # 顯示變形後的模板
        plot_image(test_multi.temp[:, :, ::-1], f'Resized Template ({scale_factor}x)')

        # 開始匹配
        print("\n開始進行多目標匹配 (預期會大翻車)...")
        test_multi.match()