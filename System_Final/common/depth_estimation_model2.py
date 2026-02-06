import cv2
import torch
import numpy 
import time
from pathlib import Path

from common.depth_anything_v2.dpt import DepthAnythingV2


class DepthEstimationModel:
    def __init__(self, model_folder='model'):
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
        }

        encoder = 'vits' # or 'vits', 'vitb'
        dataset = 'hypersim' # 'hypersim' for indoor model, 'vkitti' for outdoor model
        max_depth = 5 # 20 for indoor model, 80 for outdoor model

        # Get absolute path to checkpoints directory
        current_dir = Path(__file__).resolve().parent
        checkpoint_path = current_dir / 'checkpoints' / f'depth_anything_v2_{encoder}.pth'

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        #self.device = torch.device('cpu')
        self.model = DepthAnythingV2(**{**model_configs[encoder], 'max_depth': max_depth})
        #self.model.load_state_dict(torch.load(checkpoint_path.parent / f'depth_anything_v2_metric_{dataset}_{encoder}.pth', map_location=self.device))
        self.model.load_state_dict(torch.load(str(checkpoint_path), map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def process_frame(self, frame, debug_image=False):
        print(f"Using device: {self.device}")
        inference_time_start = time.time()
        depth = self.model.infer_image(frame) # HxW depth map in meters in numpy
        # Normalize depth map to 0–255
        depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)

        if debug_image:
            depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
            # Convert to 8-bit unsigned integer
            depth_vis = depth_vis.astype(numpy.uint8)
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
            cv2.imshow("Depth map", depth_colored)
            cv2.waitKey(0)
        
        depth_vis = depth.astype(numpy.float32)
        inference_time_stop = time.time()
        print(f"[TIME] Depth image created in {inference_time_stop-inference_time_start} seconds.")
        return depth_vis