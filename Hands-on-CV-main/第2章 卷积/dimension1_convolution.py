import matplotlib.pyplot as plt

# 一維卷積
class conv_1d():
    def __init__(self, a, b):
        # 輸入信號
        self.a = a
        # 卷積核
        self.b = b
        # 輸入信號的坐標，默認從 0 開始。
        self.ax = [i for i in range(len(a))]
        # 卷積核的坐標，默認從 0 開始。
        self.bx = [i for i in range(len(b))]

    def conv(self):
        lst1 = self.a
        lst2 = self.b
        l1 = len(lst1)
        l2 = len(lst2)
        lst1 = [0] * (l2 - 1) + lst1 + [0] * (l2 - 1)
        lst2.reverse()
        c = [0 for x in range(0, l1 + l2 - 1)]
        for i in range(l1 + l2 - 1):
            for j in range(l2):
                c[i] += lst1[i + j] * lst2[j]
        return c

    def plot(self):
        a = self.a
        b = self.b
        ax = self.ax
        bx = self.bx

        # 為了更直觀地查看結果，我們分別繪制 a, b 與它們卷積得到的信號
        plt.figure(1)
        # 圖包含 1 行 2 列子圖, 當前畫在第一行第一列上
        plt.subplot(1, 2, 1)
        plt.title('Input')
        # 為了更直觀地查看結果，我們分別繪制 a, b 與它們卷積得到的信號
        plt.figure(1)
        # 圖包含 1 行 2 列子圖, 當前畫在第一行第一列上
        plt.subplot(1, 2, 1)
        plt.title('Input')
        plt.bar(ax, a, color='lightcoral', width=0.2)
        plt.plot(ax, a, color='lightcoral')

        plt.figure(1)
        # 當前畫在第一行第二列上
        plt.subplot(1, 2, 2)
        plt.title('Kernel')
        plt.bar(bx, b, color='lightgreen', width=0.2)
        # plt.plot(bx, b, color='lightgreen')

        # 計算輸出信號及其坐標，並畫圖
        c = self.conv()
        length = len(c)
        cx = [i for i in range(length)]
        plt.figure(2)
        plt.title('Output')
        plt.bar(cx, c, color='lightseagreen', width=0.2)
        plt.plot(cx, c, color='lightseagreen')
        plt.show()
a = [0, 1, 2, 3, 2, 1,0]
b = [0, 0, 1, 0, 0]

conv = conv_1d(a, b)
conv.plot()