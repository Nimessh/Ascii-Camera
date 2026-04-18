import math
import numpy as np

class Geometry3D:
    def __init__(self, points_per_edge=10):
        self.cube_pts = []
        self.sphere_pts = []
        self._generate_geometry(points_per_edge)
        
        # Convert to numpy arrays for fast vectorized math
        self.cube_pts = np.array(self.cube_pts)
        self.sphere_pts = np.array(self.sphere_pts)
        self.num_points = len(self.cube_pts)

    def _generate_geometry(self, points_per_edge):
        step = 2.0 / (points_per_edge - 1)
        for x in np.arange(-1.0, 1.0 + step/2, step):
            for y in np.arange(-1.0, 1.0 + step/2, step):
                for z in np.arange(-1.0, 1.0 + step/2, step):
                    # Only keep surface points of the cube
                    if abs(x) >= 0.99 or abs(y) >= 0.99 or abs(z) >= 0.99:
                        self.cube_pts.append([x, y, z])
                        
                        # Map to unit sphere via vector normalization
                        mag = math.sqrt(x*x + y*y + z*z)
                        self.sphere_pts.append([x/mag, y/mag, z/mag])

    def get_morphed_points(self, morph_factor):
        """LERP between Cube (0.0) and Sphere (1.0)"""
        return self.cube_pts * (1.0 - morph_factor) + self.sphere_pts * morph_factor