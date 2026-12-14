import cv2
import numpy as np
import sys
sys.path.append("/home/dell/tang/sketch_3D/utils/imutils.py")
from imutils import crop

def get_box(img):
    # 读取二值图像


    # # 找到轮廓
    # contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #
    # # 计算矩形边界框
    # x, y, w, h = cv2.boundingRect(contours[0])
    indices = np.argwhere(img > 0)
    top, left = indices.min(axis=0)
    bottom, right = indices.max(axis=0)
    return np.array([float(left), float(top), float(right-left), float(bottom-top)])

def location_from_box(box):
    center = box[:2] + 0.5 * box[2:]
    bbox_size = max(box[2:])
    # adjust bounding box tightness
    scale = bbox_size / 200.0
    return center, scale  # , bbox_XYWH

if __name__ == "__main__" :
    file = "/home/dell/tang/sketch_3D/train_example/frame_000669_canny.png"
    img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
    box = get_box(img)
    center, scale = location_from_box(box)
    img_crop = crop(img, center,scale, [800, 800])
    cv2.imshow("img", img_crop)
    cv2.waitKey(0)





