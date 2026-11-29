**MobileNetV2 Quantization-Based Compression on CIFAR-10**  
**Overview**  
This project implements a custom quantization-based compression framework for MobileNetV2 trained on the CIFAR-10 dataset. 
The objective is to reduce both: 

* Model weight storage
* Activation memory consumption

while maintaining acceptable classification accuracy. 
The implementation uses a custom *symmetric uniform quantization* scheme and does not rely on any built-in PyTorch quantization APIs. 

🚀**Contents**
| File | Description  |
|------|---------------|
|mobilenet.py	| Defines the MobileNetV2 architecture and modifies the classifier layer for CIFAR-10 (10 classes). |
|dataloader.py	| Loads the CIFAR-10 dataset and applies preprocessing, normalization, augmentation, and Cutout regularization.|
| quantize.py	| Implements the custom symmetric uniform quantization framework, including weight quantization, activation quantization hooks, model size estimation, and compression ratio calculations.|
| train.py	| Trains the MobileNetV2 baseline model on CIFAR-10, evaluates performance, saves the best FP32 checkpoint (baseline_fp32.pt), and generates training/accuracy plots.|
| test.py	| Loads the trained baseline model, applies different weight and activation quantization configurations, computes compression statistics, evaluates accuracy, logs WandB experiments.|
| README.md	 | Project documentation, setup instructions, training procedure, compression experiments, and result summary.|
| data/baseline_fp32.pt |	Best-performing FP32 MobileNetV2 checkpoint used as the baseline for all compression experiments.|

🚀**Environment**
|Component	| Version |
|-----------|---------|
| Python	  |  3.x    |
| PyTorch	  |  2.x    |
|TorchVision |	0.x   |
| CUDA	   |  GPU Enabled |
|Random Seed |	42    |


🚀**Model Configuration**
| Parameter |	Value |
|------|---------------|
|Architecture |	MobileNetV2 |
| Width Multiplier |	1.0 |
| Optimizer |	Adam |
| Learning Rate |	0.001 |
| Batch Size |	128 |
| Epochs |	100 |
| Loss Function	| Cross Entropy Loss |

🚀**Baseline Results**
| | |
| --- | --- |
|Best | FP32 Model |
| Metric |	Value |
| Best Epoch |	98 |
|Top-1 Accuracy|	84.30% |
| Model Size |	8.53 MB |

🚀 **Best Accuracy Configuration**  
|Metric |	Value |
|--------|-------|
| Configuration |	W8A8 |
| Accuracy |	82.34% |
| Compression Ratio |	4.00× |
| Model Size |	2.13 MB |

🚀**How to Verify the Trained Model**  

Follow these steps to evaluate the trained model directly. 
1. Clone the repository  
git clone https://github.com/ramyag531/CS6886W_A2.git  
cd CS6886W_A2  
2. Install dependencies  
pip install torch torchvision matplotlib plotly pandas wandb  
3. python test.py --weight_quant_bits 8 --activation_quant_bits 8  

📝**Simple steps**  
git clone https://github.com/ramyag531/CS6886W_A2.git   
cd CS6886W_A2  
pip install torch torchvision  
python test.py --weight_quant_bits 8 --activation_quant_bits 8  
