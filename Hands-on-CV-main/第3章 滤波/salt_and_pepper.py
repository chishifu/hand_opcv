import numpy as np
import cv2
import matplotlib.pyplot as plt

# 添加椒盐噪声
def add_Salt(img, pro):
    # img 為輸入圖像
    # pro 為椒鹽噪聲的比例

    # 添加黑色像素（椒）
    noise = np.random.uniform(0, 255, img[:, :, 0].shape)
    # mask 為添加噪聲的掩模
    mask = noise < pro * 255
    # 擴展 mask 維度成為 RGB 通道一致的形狀
    mask = np.expand_dims(mask, axis=2)
    mask = np.repeat(mask, 3, axis=2)
    img = img * (1 - mask)

    # 添加白色像素（鹽）
    mask = noise > 255 - pro * 255
    mask = np.expand_dims(mask, axis=2)
    mask = np.repeat(mask, 3, axis=2)
    noise_img = 255 * mask + img * (1 - mask)

    return noise_img

# 讀取圖像
img = cv2.imread('lenaface.jpg')

# 添加椒鹽噪聲的圖像
img_salt = add_Salt(img, 0.05)

# 顯示圖像（OpenCV 預設是 BGR，要轉成 RGB）
plt.imshow(img_salt[:, :, ::-1])
plt.axis('off')
plt.show()
