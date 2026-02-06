# OpenVino accelerated models. 
This model folder contains CPU OpenVino accelerated models:
- A small input resolution model accelerated with fp16 method and using the small Depth Anything V2 model (inference time >0.1s). (size 224x224 input images)
- A higher input resolution model accelerated with fp16 method and using the small Depth Anything V2 model (inference time >0.5s). (size 448x448 input images)
- A higher input resolution model accelerated with fp16 method and using the base Depth Anything V2 model (inference time >2s)

It is important to know that this is done on an intel CPU.