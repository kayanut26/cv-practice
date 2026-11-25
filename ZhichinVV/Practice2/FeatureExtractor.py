import cv2 as cv
import abc

class FeatureExtractor(abc.ABC):

    @abc.abstractmethod
    def detect_and_compute(self, img):
        raise ValueError(f'Not implemented')

class ClassicalExtractor(FeatureExtractor):

    def __init__(self, img):
        self.img = img

    def detect_and_compute(self, img):
        sift = cv.SIFT_create()
        kp, des = sift.detectAndCompute(img, None)    #keypoints and descriptors(N, 128)
        return kp, des


class CnnExtractorBase(FeatureExtractor):

    def __init__(self, img):
        self.img = img

    def detect_and_compute(self, img):
        return super().detect_and_compute(img)

