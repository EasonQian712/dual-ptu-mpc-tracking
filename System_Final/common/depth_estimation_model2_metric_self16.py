import cv2
import torch
import numpy as np
import time
from pathlib import Path
import openvino as ov
from openvino.runtime import Core
import openvino.tools.mo as mo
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
        max_depth = 20 # 20 for indoor model, 80 for outdoor model

        # Get absolute paths
        current_dir = Path(__file__).resolve().parent
        checkpoint_path = current_dir / 'checkpoints' / f'depth_anything_v2_metric_{dataset}_{encoder}.pth'
        
        # Get path to parent directory (System_Final) for model folder
        model_dir = current_dir.parent / model_folder

        #self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device('cpu')
        self.model = DepthAnythingV2(**{**model_configs[encoder], 'max_depth': max_depth})
        #self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.load_state_dict(torch.load(str(checkpoint_path), map_location=self.device))
        self.model.eval()

        # Create new model flag, so if you want to change the learned model, and create your own, please flag this to False.
        # Afterwards (so after running once system_total for example) you can set this flag to True
        already_compiled = True

        if already_compiled is True:
            self.core = ov.Core()
            model_xml_path = model_dir / "depth_anything_v2_vits_openvino_metric_fp16.xml"
            self.ov_model = self.core.read_model(str(model_xml_path))
            self.compiled_model = self.core.compile_model(self.ov_model, "CPU")
            
            self.input_layer = self.compiled_model.input(0)
            self.output_layer = self.compiled_model.output(0)

        else:
            # Define input for inference
            static_shape = (1, 3, 448, 448) # Train the model on a certain input resolution. 
            dummy_input = torch.randn(*static_shape)
            # Convert with fixed shape
            self.ov_model = mo.convert_model(self.model,example_input=dummy_input,compress_to_fp16=True,input=[[static_shape]])  # explicitly declare input shape
            # Compile for CPU
            self.core = Core()
            self.compiled_model = self.core.compile_model(self.ov_model, device_name="CPU")
            # Get input/output names
            self.input_layer = self.compiled_model.input(0)
            self.output_layer = self.compiled_model.output(0)
            ov.save_model(self.ov_model, "model/depth_anything_v2_vits_openvino_metric_fp16.xml")

    def process_frame(self, frame, debug_image=False):
        print(f"Using device: {self.device}")
        inference_time_start = time.time()
        # Pre-process
        input_shape = self.input_layer.partial_shape
        if input_shape.is_dynamic:
            raise ValueError(f"Model input shape is dynamic: {input_shape}. Please provide a fixed input size.")
        input_res = tuple(dim.get_length() for dim in input_shape[-2:])

        img = cv2.resize(frame, tuple(reversed(input_res)))  # (W, H)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None, ...]  # Shape: [1, 3, H, W]

        # Inference
        result = self.compiled_model([img])[self.output_layer]
        
        # Squeeze and resize to original frame size
        depth_map = np.squeeze(result)
        depth_map = cv2.resize(depth_map, (frame.shape[1], frame.shape[0]))  # W x H

        if debug_image:
            depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX) # Normalize depth map for better visualization. 
            # Convert to 8-bit unsigned integer
            depth_vis = depth_vis.astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
            cv2.imshow("Depth map", depth_colored)
            cv2.waitKey(0)
        
        depth_vis = depth_map.astype(np.float32) # Set depth_vis (back) to the original depth map. 
        inference_time_stop = time.time()
        print(f"[TIME] Depth image created in {inference_time_stop-inference_time_start} seconds.")
        return depth_vis