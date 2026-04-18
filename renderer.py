import cv2
import numpy as np

class ASCIIRenderer:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        # ASCII density characters (Dark to Light)
        self.chars = " .:-=+*#%@"
        self.font = cv2.FONT_HERSHEY_PLAIN

    def project_and_draw(self, points, rot_x, rot_y, scale):
        # 1. Scale
        points = points * (scale * 1.5)
        
        # 2. Vectorized Rotation (Y then X)
        cos_y, sin_y = np.cos(rot_y), np.sin(rot_y)
        rot_mat_y = np.array([
            [cos_y, 0, sin_y],
            [0, 1, 0],
            [-sin_y, 0, cos_y]
        ])
        points = np.dot(points, rot_mat_y.T)
        
        cos_x, sin_x = np.cos(rot_x), np.sin(rot_x)
        rot_mat_x = np.array([
            [1, 0, 0],
            [0, cos_x, -sin_x],
            [0, sin_x, cos_x]
        ])
        points = np.dot(points, rot_mat_x.T)
        
        # 3. Vectorized Perspective Projection
        z_offset = 4.0
        fov = 500
        
        # Prevent division by zero
        z_shifted = points[:, 2] + z_offset
        z_shifted[z_shifted == 0] = 0.001 
        
        z_scale = fov / z_shifted
        px = points[:, 0] * z_scale + self.width / 2
        py = points[:, 1] * z_scale + self.height / 2
        pz = points[:, 2] # Keep original Z for depth sorting
        
        # 4. Render to a blank canvas
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Sort points by Z depth (Painters algorithm)
        projected = np.column_stack((px, py, pz))
        projected = projected[projected[:, 2].argsort()[::-1]] 

        # Draw ASCII points
        for x, y, z in projected:
            if 0 <= x < self.width and 0 <= y < self.height:
                # Map Z (-2.0 to 2.0 roughly) to char index
                char_idx = int(((z + 2.0) / 4.0) * len(self.chars))
                char_idx = max(0, min(len(self.chars) - 1, char_idx))
                
                cv2.putText(
                    canvas, 
                    self.chars[char_idx], 
                    (int(x), int(y)), 
                    self.font, 
                    1.0, 
                    (0, 255, 204), # Neon Cyan color (BGR)
                    1, 
                    cv2.LINE_AA
                )
                
        return canvas