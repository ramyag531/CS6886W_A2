import torch
import copy

def get_model_size_mb(model):

    total_params = 0

    for p in model.parameters():
        total_params += p.numel()

    size_bytes = total_params * 4

    return size_bytes / (1024**2)
    
def quantize_tensor(tensor, bits):
    if bits == 32 or bits is None:
        return tensor

    # Use qmax limit to represent signed dynamic integer range
    qmax = (2 ** (bits - 1)) - 1
    max_val = torch.max(torch.abs(tensor))

    if max_val == 0:
        return tensor

    scale = max_val / qmax

    # Map continuous float values to safe discrete integer steps
    q_tensor = torch.round(tensor / scale)
    q_tensor = torch.clamp(q_tensor, -qmax, qmax)

    # Dequantize
    dequant_tensor = q_tensor * scale
    return dequant_tensor, scale

def quantize_model(model, bits):
    model_copy = copy.deepcopy(model)
    
    # 1. Quantize model weights correctly and update the parameters in-place safely
    for name, param in model_copy.named_parameters():
        if "bn" in name.lower():
            continue
        if bits == 32:
            continue

        res = quantize_tensor(param.data, bits)
        if isinstance(res, tuple):
            param.data.copy_(res[0])
        else:
            param.data.copy_(res)

    return model_copy

def get_quantized_size_mb_fixed(model, bits):
    total_params = sum(p.numel() for p in model.parameters())
    num_tensors = len(list(model.parameters()))
    quantized_weight_bytes = total_params * bits / 8
    overhead_bytes = num_tensors * 4
    total_bytes = quantized_weight_bytes + overhead_bytes
    return total_bytes / (1024**2)

def quantize_activation(bits):
    def hook(module, input, output):
        if bits == 32:
            return output
        # Dynamically quantize activation output using the existing helper logic
        res = quantize_tensor(output, bits)
        if isinstance(res, tuple):
            return res[0]
        return res
    return hook

