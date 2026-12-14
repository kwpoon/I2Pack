"""Local addition-only updates for the capped anisotropic distance field."""
import numpy as np
from scipy.ndimage import maximum_filter


def add_occupancy_sdf(previous_sdf, added):
    result = previous_sdf.copy()
    points = np.argwhere(added)
    if not len(points):
        return result
    # Distances >=5 cannot lower the capped field; four shells suffice.
    lo = np.maximum(points.min(axis=0) - [4,4,20], 0)
    hi = np.minimum(points.max(axis=0) + [5,5,21], added.shape)
    region = tuple(slice(int(a), int(b)) for a,b in zip(lo,hi))
    reached = added[region].copy()
    distance = np.full(reached.shape, 5., dtype=np.float32)
    distance[reached] = 0
    for radius in range(1,5):
        reached = maximum_filter(reached, size=(3,3,11), mode='constant', cval=0)
        distance[reached & (distance == 5)] = radius
    result[region] = np.minimum(result[region], distance)
    return result


def heightmap_occupancy(heightmap, height=150):
    return np.arange(height)[None,None,:] < heightmap[:,:,None]
