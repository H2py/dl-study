import numpy as np
import cv2 as cv

def vertical_edge_detect(img):
    """edge detector

    Args:
        image (_type_): _description_
    """
    img_small = cv.resize(img, (600, 900))
    gray = cv.cvtColor(img_small, cv.COLOR_BGR2GRAY)

    filter = np.array([[1,0,-1],
                       [1,0,-1],
                       [1,0,-1]])

    h,w = gray.shape

    output = np.zeros((h-2, w-2), dtype=np.float32)

    for y in range(h-2):
        for x in range(w-2):
            region = img_small[y:y+3, x:x+3]
            output[y,x] = np.sum(region * filter)

    edge_img = np.clip(np.abs(output), 0, 255).astype(np.uint8)
    return edge_img

def horizontal_edge_detect(img):
    img_small = cv.resize(img, (600, 900))
    gray = cv.cvtColor(img_small, cv.COLOR_BGR2GRAY)

    h,w = gray.shape
    output = np.zeros((h-2, w-2), dtype=np.float32)

    filter = np.array([[1,1,1],
                       [0,0,0],
                       [-1,-1,-1]])

    for y in range(h-2):
        for x in range(w-2):
            region = gray[y:y+3, x:x+3]
            output[y, x] = np.sum(region * filter)

    edge_img = np.clip(np.abs(output), 0, 255).astype(np.uint8)
    return edge_img
    

def main():
    img = cv.imread('image/church.png')
    edge_image = horizontal_edge_detect(img)
    cv.imshow("Church", edge_image)
    cv.waitKey(0)
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()