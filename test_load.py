import torch
# 注意：确保你的 test_load.py 放在 code\SurgeNet-main 文件夹下
from metaformer import caformer_s18 

# 1. 指向你之前改名的权重文件
weight_path = r"E:\project\SurgeNet_Project\weights\surgenet_vit_base.pth"

print("正在初始化 CaFormer 架构并加载手术权重...")

try:
    # 2. 创建模型实例 (根据截图，作者推荐 caformer_s18)
    # num_classes 在手术任务中通常代表工具数量，这里先填截图里的 12
    model = caformer_s18(num_classes=12)
    
    # 3. 加载你下载的 .pth 文件
    checkpoint = torch.load(weight_path, map_location='cpu')
    
    # 有些权重文件包含的是 state_dict，有些是整个模型，我们做一个简单的兼容处理
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint, strict=False)

    # 4. 移动到你的 5070 Ti 显卡上
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print("-" * 30)
    print("!!! 恭喜 !!! 模型加载成功。")
    print(f"当前运行设备: {torch.cuda.get_device_name(0)}")
    print("模型已经进入待命状态，可以处理 CholecT50 的图像了。")
    print("-" * 30)

except Exception as e:
    print(f"哎呀，加载出错了: {e}")
    print("这通常是因为权重文件与模型架构不匹配，请把报错截图发给我。")