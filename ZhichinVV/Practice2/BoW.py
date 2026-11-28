import matplotlib.pyplot as plt
import pandas as pd
import joblib
import seaborn as sns
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

class BagOfWords():
    def __init__(self, k):
        self.k = k
        self.kmeans = None
        self.clf = None
        self.class_names = None

    def build_vocabulary(self, des_list):
        if des_list is None:
            return np.zeros(self.k, dtype=np.float32)
        des_stack = np.vstack(des_list).astype(np.float32)
        self.kmeans = MiniBatchKMeans(n_clusters=self.k, batch_size=1024, random_state=42)
        self.kmeans.fit(des_stack)
    
    def histogram(self, des):
        if des is None:
                    return np.zeros(self.k, dtype=np.float32)
        hist = np.bincount(self.kmeans.predict(des.astype(np.float32)),
                            minlength=self.k).astype(np.float32)

        total = hist.sum()
        if total > 0:
            hist /= total

        return hist

    def fit(self, des_list, labels, class_names):
        self.class_names = class_names
        self.build_vocabulary(des_list)

        X = []
        for d in des_list:
            X.append(self.histogram(d))
        X = np.array(X)

        self.clf = make_pipeline(StandardScaler(),
                                  LinearSVC(random_state=42, max_iter=5000, dual="auto"))
        print(X.shape, len(labels))
        self.clf.fit(X, labels)
        
    def predict(self, des):
        if des is None:
            raise ValueError('Descriptors not found')
        hist = self.histogram(des)
        pred = self.clf.predict(hist[np.newaxis, :])[0]
        class_name = self.class_names[pred]

        return hist, class_name

    def visual_hist(self, hist):
        plt.hist(hist, bins=self.k, color='skyblue', edgecolor='black')
        plt.title("Word frequency")

def save_model(bow, path):
    joblib.dump(bow, path)

def load_model(path):
    return joblib.load(path)




