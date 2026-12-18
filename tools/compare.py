import sys
import numpy as np

ref = np.fromfile(sys.argv[1], dtype=np.float32).astype(np.float64)
ours = np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64)
print("largest difference:", np.max(np.abs(ref - ours)))

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

p, q = softmax(ref), softmax(ours)
print("KL divergence:     ", np.sum(p * (np.log(p) - np.log(q))))
print("top 5 (reference): ", np.argsort(ref)[-5:][::-1])
print("top 5 (ours):      ", np.argsort(ours)[-5:][::-1])
