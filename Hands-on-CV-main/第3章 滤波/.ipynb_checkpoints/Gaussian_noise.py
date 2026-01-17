import cv2
import numpy as np
import matplotlib.pyplot as plt


def add_Gaussian(img, sigma=20, mean=0):
    """
    在圖片的 L (亮度) 通道添加高斯雜訊
    """
    # 1. 將圖片從 BGR (藍綠紅) 轉換到 LAB 色彩空間
    # LAB 分別代表：L=亮度, A=紅綠維度, B=黃藍維度
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)

    # 2. 生成高斯雜訊
    # 雜訊的大小只需跟 L 通道 (lab[:, :, 0]) 一樣大即可
    noise = np.random.normal(mean, sigma, lab[:, :, 0].shape)

    # 3. 將圖片轉為 float 類型，避免計算時發生溢位 (Overflow)
    lab = lab.astype(float)

    # 4. 將雜訊加到 L 通道 (只改變亮度，不改變顏色)
    lab[:, :, 0] = lab[:, :, 0] + noise

    # 5. 數值限制 (Clip)
    # 相加後數值可能會超過 255 或小於 0，必須限制在 0-255 之間
    lab[:, :, 0] = np.clip(lab[:, :, 0], 0, 255)

    # 6. 轉回 uint8 (圖片格式)
    lab = lab.astype(np.uint8)

    # 7. 將圖片轉回 BGR 空間以便 OpenCV 或 Matplotlib 顯示
    noise_img = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)

    return noise_img


# ==========================================
# 主程式執行區
# ==========================================

# 步驟 A: 讀取圖片
# 你可以把 'your_image.jpg' 換成你電腦裡真正的圖片路徑
# 如果沒有圖片，這段程式會自動畫一張灰色的圖給你測試
img_path = 'lenna.png'  # 這裡換成你的圖片路徑
img = cv2.imread(img_path)

if img is None:
    print(f"找不到圖片 {img_path}，正在生成一張測試圖...")
    # 建立一張 512x512 的灰色圖片
    img = np.ones((512, 512, 3), dtype=np.uint8) * 128
    # 畫個藍色方塊和紅色圓形，方便觀察
    cv2.rectangle(img, (100, 100), (300, 300), (255, 0, 0), -1)
    cv2.circle(img, (400, 400), 50, (0, 0, 255), -1)

# 步驟 B: 呼叫函數添加雜訊
print("正在添加高斯雜訊...")
# sigma 越大，雜點越明顯
img_gaussian = add_Gaussian(img, sigma=40, mean=0)

# 步驟 C: 顯示結果
plt.figure(figsize=(10, 5))

# 顯示原圖 (記得 OpenCV 是 BGR，Matplotlib 是 RGB，所以要用 [:,:,::-1] 轉一下)
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(img[:, :, ::-1])
plt.axis('off')

# 顯示加了雜訊的圖
plt.subplot(1, 2, 2)
plt.title("Gaussian Noise (Sigma=40)")
plt.imshow(img_gaussian[:, :, ::-1])
plt.axis('off')

plt.show()