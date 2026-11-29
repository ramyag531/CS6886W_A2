import torch
import pandas as pd
import wandb
import os

from mobilenet import *
from quantize import *
from dataloader import *

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

model = MobileNetV2_CIFAR10().to(device)

model.load_state_dict(
    torch.load(
        "data/baseline_fp32.pt",
        map_location=device
    )
)
_, test_loader = GetCifar10(128)
fp32_size = get_model_size_mb(model)
os.makedirs("data", exist_ok=True)

def eval(model,data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in data:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    acc = 100. * correct / total
    return acc

configs = [
    (8,8),
    (8,6),
    (8,4),
    (6,8),
    (6,6),
    (6,4),
    (4,8),
    (4,6),
    (4,4)
]

# Initialize the results list
results = []

try:
    wandb.login()
except:
    print("wandb login skipped")

for wbits, abits in configs:

      wandb.init(
      project="mobilenet-compression",
      name=f"W{wbits}A{abits}",
       reinit=True
      )

    # Use the safe quantization function that unpacks the tensor/scale tuple correctly
    qmodel = quantize_model(
        model,
        wbits,
    )
    qmodel = qmodel.to(device)

    torch.save(qmodel.state_dict(), f"data/quantized_w{wbits}_a{abits}.pt")

    # Register forward hooks on all Convolution and Linear layers to quantize activations dynamically
    hooks = []
    for layer in qmodel.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(layer.register_forward_hook(quantize_activation(abits)))

    acc = eval(
        qmodel,
        test_loader
    )

    # Remove hooks
    for h in hooks:
        h.remove()

    # Calculate size using the patched function
    model_size = get_quantized_size_mb_fixed(
               model,
               wbits
    )
    ratio = (
        fp32_size /
        model_size
    )

    results.append([
        f"W{wbits}A{abits}",
        wbits,
        abits,
        round(ratio, 2),
        round(model_size, 2),
        round(acc, 2)
    ])

    wandb.log({
      "weight_bits": wbits,
      "activation_bits": abits,
      "ratio": ratio,
      "model_size_mb": model_size,
      "accuracy": acc
    })

    wandb.finish()

    print(
        f"wBits={wbits} "
        f"abits={abits} "
        f"Compression Ratio={round(ratio, 2)} "
        f"Model Size={round(model_size, 2)} MB "
        f"Accuracy={acc:.2f}%"
    )
   
df = pd.DataFrame(
    results,
    columns=[
        "Run",
        "WBits",
        "ABits",
        "Compression Ratio",
        "Model Size (MB)",
        "Quantized Acc (%)"
    ]
)

df.to_csv(
    "compression_results.csv",
    index=False
)

print(df)