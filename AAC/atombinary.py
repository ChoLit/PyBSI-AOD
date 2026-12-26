import numpy as np
from AAC.atomfind import atomfind


def atombinary(img, rois, threshold, width=5):
    atom = np.zeros((len(rois)),dtype='int')
    w = int((width - 1) / 2)
    for j, roi in enumerate(rois):
        x, y = roi
        # print(x)
        x = int(x)
        y = int(y)
        tmp = img[y - w:y + w, x - w:x + w]
        # print(np.sum(tmp))
        atom[j] = int(np.sum(tmp) > threshold)
    return atom


