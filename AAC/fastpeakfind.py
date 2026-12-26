# Translate from the MATLAB code FastPeakFind.m by Adi Natan (natan@stanford.edu)

import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt


def conv2(x, y, mode='same'):
    return np.rot90(signal.convolve2d(np.rot90(x, 2), np.rot90(y, 2), mode=mode), 2)


def gaussfil(size, sigma):
    xc = (size + 1) / 2
    x = np.linspace(1, size, size)
    y = np.linspace(1, size, size)
    xv, yv = np.meshgrid(x, y)
    fil = 1 / (2 * np.pi * sigma ** 2) * np.exp(-((xv - xc) ** 2 + (yv - xc) ** 2) / (2 * sigma ** 2))
    return fil


def peakfind2(img, thres, fig=0):
    if np.max(img) <= 1:
        img = img * (2 ** 16) / np.max(img)
    img = img.astype('uint16')

    flit = gaussfil(7, 1)
    edg = 3
    cent = np.array([])
    if np.any(img):
        d = signal.medfilt(img, (3, 3))

        if d.dtype == 'uint8':
            d = d * np.uint8(d > thres)
        else:
            d = d * np.uint16(d > thres)
        #
        if np.any(d):
            d = conv2(d.astype('float32'), flit, 'same')
            d = d * (d > (0.9 * thres))

            sd = d.shape
            x, y = np.where(d[edg:sd[0] - edg + 1, edg:sd[1] - edg + 1] != 0)

            # cent = np.array([])

            x = x + edg
            y = y + edg

            for j in range(y.shape[0]):
                # cent = np.append(cent, [ x[j], y[j] ])
                if (d[x[j], y[j]] > d[x[j] - 1, y[j] - 1]) & \
                        (d[x[j], y[j]] > d[x[j] - 1, y[j]]) & \
                        (d[x[j], y[j]] > d[x[j] - 1, y[j] + 1]) & \
                        (d[x[j], y[j]] > d[x[j], y[j] + 1]) & \
                        (d[x[j], y[j]] > d[x[j] + 1, y[j] + 1]) & \
                        (d[x[j], y[j]] > d[x[j] + 1, y[j]]) & \
                        (d[x[j], y[j]] > d[x[j] + 1, y[j] - 1]) & \
                        (d[x[j], y[j]] > d[x[j], y[j] - 1]):
                    cent = np.append(cent, [y[j], x[j]])
            if fig == 1:
                print(cent)
                # plt.imshow(d)
                plt.imshow(img)
                plt.plot(cent[0::2], cent[1::2], 'rs', fillstyle='none')
                plt.show()
    return cent


if __name__ == '__main__':
    d0 = (2 ** 14) * (np.random.rand(1024, 512) > 0.99995)
    d0 = d0.astype('float32')
    d0 = conv2(d0, gaussfil(15, 3)) + (2 ** 8) * np.random.rand(1024, 512)
    d0 = d0.astype('uint16')
    thres0 = 0.5 * np.max(d0)
    cents = peakfind2(d0, thres0, 0)

    plt.imshow(d0)
    plt.plot(cents[0::2], cents[1::2], 'rs', fillstyle='none')
    plt.show()

    # print([cents[0::2],cents[1::2]])
