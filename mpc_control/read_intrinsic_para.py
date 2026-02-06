import numpy as np

K_left = np.array([
    [457.5087232485127,   0.,   330.18837043177524],
    [0.,    460.1077749133046,  251.00517919303903],
    [0.,     0.,    1. ]
], dtype=np.float32)

K_right = np.array([
    [528.5503037053345,   0.,   316.5128483938095],
    [0.,    531.0345668537574,  281.421041756765],
    [0.,     0.,    1. ]
], dtype=np.float32)

dist_left = np.array([-0.41900551209926806, 0.24653875636628134, -0.002592209203641203, -0.0005699026089182314, -0.0924671629323123], dtype=np.float32)
dist_right = np.array([-0.4889140222718307, 0.28033648936927885, -0.011431478390840596, 0.006541032337104416, -0.0958998359161786], dtype=np.float32)

np.savez("left_intrinsics.npz", K=K_left, dist=dist_left)
np.savez("right_intrinsics.npz", K=K_right, dist=dist_right)
