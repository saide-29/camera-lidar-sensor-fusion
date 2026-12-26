from sklearn.cluster import DBSCAN
import numpy as np

def cluster_depths(depths, eps, min_samples):
    clustering = DBSCAN(eps=eps, min_samples=min_samples)
    depths = np.array(depths).reshape(-1,1)
    label = clustering.fit_predict(depths)

    return label