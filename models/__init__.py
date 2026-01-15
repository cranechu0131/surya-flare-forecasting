"""
Solar Flare Forecasting Models - Robust Version
智能降级: 如果版本不足，自动跳过 ViT/Swin，继续用 EfficientNet/DenseNet/MobileNet
"""

# ============================================================================
# Legacy models (向后兼容 - 总是可用)
# ============================================================================
from .resnet import ResNet18, ResNet34, ResNet50
from .alexnet import AlexNet
from .baseline import SimpleBaseline

# ============================================================================
# 新模型导入 (智能降级版本)
# ============================================================================

_NEW_MODELS_AVAILABLE = False
_VIT_SWIN_AVAILABLE = False

# 尝试导入基础模型 (EfficientNet, DenseNet, MobileNet)
try:
    from .new_baselines import (
        EfficientNetB0, EfficientNetB3, EfficientNetB5, EfficientNetB7,
        DenseNet121, DenseNet161, DenseNet201,
        MobileNetV3Large, MobileNetV3Small,
    )
    _NEW_MODELS_AVAILABLE = True
    print("✅ 基础新模型已加载: EfficientNet, DenseNet, MobileNet")
except ImportError as e:
    print(f"⚠️  基础新模型加载失败: {e}")
    # 定义占位符
    EfficientNetB0 = None
    EfficientNetB3 = None
    EfficientNetB5 = None
    EfficientNetB7 = None
    DenseNet121 = None
    DenseNet161 = None
    DenseNet201 = None
    MobileNetV3Large = None
    MobileNetV3Small = None

# 尝试导入高级模型 (ViT, Swin, CNN-ViT) - 需要 torchvision>=0.16.0
try:
    from .new_baselines import (
        ViTB16, ViTL16,
        SwinTransformerT, SwinTransformerS, SwinTransformerB,
        CNNViTHybrid, EnsembleClassifier,
    )
    _VIT_SWIN_AVAILABLE = True
    print("✅ 高级模型已加载: ViT, Swin, CNN-ViT, Ensemble")
except ImportError as e:
    print(f"⚠️  高级模型加载失败 (需要 torchvision>=0.16.0): {e}")
    print("   💡 升级方案: pip install --upgrade torchvision>=0.16.0")
    # 定义占位符
    ViTB16 = None
    ViTL16 = None
    SwinTransformerT = None
    SwinTransformerS = None
    SwinTransformerB = None
    CNNViTHybrid = None
    EnsembleClassifier = None

# ============================================================================
# 导出列表
# ============================================================================
__all__ = [
    # Legacy models (总是可用)
    'ResNet18', 'ResNet34', 'ResNet50',
    'AlexNet', 'SimpleBaseline',
    # Basic new models (通常可用)
    'EfficientNetB0', 'EfficientNetB3', 'EfficientNetB5', 'EfficientNetB7',
    'DenseNet121', 'DenseNet161', 'DenseNet201',
    'MobileNetV3Large', 'MobileNetV3Small',
    # Advanced models (可能不可用)
    'ViTB16', 'ViTL16',
    'SwinTransformerT', 'SwinTransformerS', 'SwinTransformerB',
    'CNNViTHybrid', 'EnsembleClassifier',
]

# ============================================================================
# 辅助函数
# ============================================================================
def is_model_available(model_name):
    """检查模型是否可用"""
    legacy = ['resnet18', 'resnet34', 'resnet50', 'alexnet', 'simplebaseline']
    basic = ['efficientnetb0', 'efficientnetb3', 'efficientnetb5', 'efficientnetb7',
             'densenet121', 'densenet161', 'densenet201',
             'mobilenetv3large', 'mobilenetv3small']
    advanced = ['vitb16', 'vitl16', 'swintransformert', 'swintransformers',
                'swintransformerb', 'cnnvithybrid', 'ensembleclassifier']
    
    name_lower = model_name.lower().replace('_', '')
    
    if name_lower in legacy:
        return True
    if name_lower in basic:
        return _NEW_MODELS_AVAILABLE
    if name_lower in advanced:
        return _VIT_SWIN_AVAILABLE
    return False

def list_available_models():
    """列出所有可用的模型"""
    legacy = ['ResNet18', 'ResNet34', 'ResNet50', 'AlexNet', 'SimpleBaseline']
    
    available = legacy[:]
    
    if _NEW_MODELS_AVAILABLE:
        available.extend([
            'EfficientNetB0', 'EfficientNetB3', 'EfficientNetB5', 'EfficientNetB7',
            'DenseNet121', 'DenseNet161', 'DenseNet201',
            'MobileNetV3Large', 'MobileNetV3Small',
        ])
    
    if _VIT_SWIN_AVAILABLE:
        available.extend([
            'ViTB16', 'ViTL16',
            'SwinTransformerT', 'SwinTransformerS', 'SwinTransformerB',
            'CNNViTHybrid', 'EnsembleClassifier',
        ])
    
    return available

# 打印状态
available = list_available_models()
print(f"📊 共有 {len(available)} 个模型可用")
if not _VIT_SWIN_AVAILABLE and _NEW_MODELS_AVAILABLE:
    print("💡 提示: 升级 torchvision 可解锁 ViT/Swin/CNN-ViT 模型")
