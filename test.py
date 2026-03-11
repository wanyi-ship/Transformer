# test_transformer.py
import torch
import torch.nn as nn
from main import Transformer  # ✅ 正确导入

# 设置随机种子
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

def get_device():
    """获取可用设备"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        print("⚠️ CUDA 不可用，使用 CPU")
        return torch.device("cpu")

def test_transformer_basic():
    """测试 1: 基本前向传播"""
    print("\n" + "="*60)
    print("测试 1: 基本前向传播")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    batch_size = 2
    src_len = 10
    trg_len = 8
    
    src = torch.randint(1, 50, (batch_size, src_len)).to(device)
    trg = torch.randint(1, 50, (batch_size, trg_len)).to(device)
    
    out = model(src, trg)
    
    expected_shape = (batch_size, trg_len, 100)
    assert out.shape == expected_shape, f"期望 {expected_shape}, 得到 {out.shape}"
    print(f"✅ 输出形状正确：{out.shape}")
    print(f"✅ 测试 1 通过!\n")


def test_transformer_with_padding():
    """测试 2: Padding Mask 测试"""
    print("="*60)
    print("测试 2: Padding Mask 测试")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    batch_size = 2
    src = torch.tensor([
        [1, 5, 6, 4, 3, 9, 5, 2, 0, 0],
        [1, 8, 7, 3, 4, 5, 6, 7, 2, 0]
    ]).to(device)
    
    trg = torch.tensor([
        [1, 7, 4, 3, 5, 9, 2, 0, 0],
        [1, 5, 6, 2, 4, 7, 6, 2, 0]
    ]).to(device)
    
    src_mask = model.make_src_mask(src)
    assert src_mask.dtype == torch.bool
    assert src_mask[0, 0, 0, 8] == False
    assert src_mask[0, 0, 0, 0] == True
    print(f"✅ src_mask 正确屏蔽了 padding 位置")
    
    trg_mask = model.make_trg_mask(trg)
    assert trg_mask.dtype == torch.bool
    assert trg_mask[0, 0, 0, 1] == False  # 未来位置
    assert trg_mask[0, 0, 1, 1] == True   # 当前位置
    assert trg_mask[0, 0, 0, 7] == False  # padding
    print(f"✅ trg_mask 正确屏蔽了未来位置和 padding")
    
    out = model(src, trg)
    print(f"✅ 输出形状：{out.shape}")
    print(f"✅ 测试 2 通过!\n")


def test_transformer_gradient_flow():
    """测试 3: 梯度流动测试"""
    print("="*60)
    print("测试 3: 梯度流动测试")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    model.train()
    
    src = torch.randint(1, 50, (2, 10)).to(device)
    trg = torch.randint(1, 50, (2, 8)).to(device)
    target = torch.randint(0, 100, (2, 8)).to(device)
    
    out = model(src, trg)
    
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    loss = criterion(out.view(-1, out.shape[-1]), target.view(-1))
    loss.backward()
    
    has_gradient = False
    for name, param in model.named_parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_gradient = True
            break
    
    assert has_gradient, "模型参数应该有梯度"
    print(f"✅ 梯度正常流动")
    print(f"✅ 损失值：{loss.item():.4f}")
    print(f"✅ 测试 3 通过!\n")


def test_transformer_different_lengths():
    """测试 4: 不同序列长度测试"""
    print("="*60)
    print("测试 4: 不同序列长度测试")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    test_cases = [
        (1, 5, 3),
        (2, 10, 8),
        (4, 20, 15),
        (1, 30, 25),
    ]
    
    for batch, src_len, trg_len in test_cases:
        src = torch.randint(1, 50, (batch, src_len)).to(device)
        trg = torch.randint(1, 50, (batch, trg_len)).to(device)
        
        out = model(src, trg)
        expected = (batch, trg_len, 100)
        
        assert out.shape == expected
        print(f"✅ 批次={batch}, src_len={src_len}, trg_len={trg_len} → 输出 {out.shape}")
    
    print(f"✅ 测试 4 通过!\n")


def test_transformer_parameter_count():
    """测试 5: 参数量统计"""
    print("="*60)
    print("测试 5: 参数量统计")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=10000,
        trg_vocab_size=10000,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=256,
        num_layers=6,
        forward_expansion=4,
        heads=8,
        dropout=0.1,
        device=device,
        max_length=100
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量：{total_params:,}")
    print(f"可训练参数：{trainable_params:,}")
    
    assert 1_000_000 < total_params < 50_000_000, f"参数量异常：{total_params}"
    print(f"✅ 参数量在合理范围内")
    print(f"✅ 测试 5 通过!\n")


def test_transformer_mask_values():
    """测试 6: Mask 值验证"""
    print("="*60)
    print("测试 6: Mask 值验证")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    src = torch.tensor([
        [1, 2, 3, 0, 0],
        [4, 5, 6, 7, 0]
    ]).to(device)
    
    trg = torch.tensor([
        [1, 2, 0, 0, 0],
        [3, 4, 5, 6, 0]
    ]).to(device)
    
    src_mask = model.make_src_mask(src)
    trg_mask = model.make_trg_mask(trg)
    
    print("src_mask[0] 可视化:")
    print(src_mask[0, 0, 0, :].cpu().numpy().astype(int))
    assert src_mask[0, 0, 0, :3].all()
    assert not src_mask[0, 0, 0, 3:].any()
    print(f"✅ src_mask 值正确")
    
    print("\ntrg_mask[0] 可视化:")
    print(trg_mask[0, 0, :, :].cpu().numpy().astype(int))
    
    # ✅ 修复后的逻辑
    for i in range(5):
        for j in range(5):
            is_padding = (trg[0, j] == 0)
            is_future = (j > i)
            
            if is_padding or is_future:
                assert trg_mask[0, 0, i, j] == False, f"位置 ({i},{j}) 应该是 False"
            else:
                assert trg_mask[0, 0, i, j] == True, f"位置 ({i},{j}) 应该是 True"
    
    print(f"✅ trg_mask 值正确")
    print(f"✅ 测试 6 通过!\n")


def test_transformer_inference_mode():
    """测试 7: 推理模式测试"""
    print("="*60)
    print("测试 7: 推理模式测试")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    model.eval()
    
    src = torch.randint(1, 50, (1, 10)).to(device)
    trg = torch.randint(1, 50, (1, 8)).to(device)
    
    with torch.no_grad():
        out = model(src, trg)
    
    assert out.requires_grad == False
    print(f"✅ 推理模式无梯度")
    print(f"✅ 输出形状：{out.shape}")
    print(f"✅ 测试 7 通过!\n")


def test_transformer_save_load():
    """测试 8: 模型保存与加载"""
    print("="*60)
    print("测试 8: 模型保存与加载")
    print("="*60)
    
    device = get_device()
    
    model = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    
    src = torch.randint(1, 50, (1, 10)).to(device)
    trg = torch.randint(1, 50, (1, 8)).to(device)
    
    # 保存前输出
    model.eval()
    with torch.no_grad():
        out1 = model(src, trg)
    
    # 保存
    torch.save(model.state_dict(), "test_transformer.pth")
    print(f"✅ 模型已保存")
    
    # 加载到新模型
    model2 = Transformer(
        src_vocab_size=100,
        trg_vocab_size=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        embed_size=128,
        num_layers=2,
        forward_expansion=2,
        heads=4,
        dropout=0.1,
        device=device,
        max_length=50
    ).to(device)
    model2.load_state_dict(torch.load("test_transformer.pth", weights_only=True))
    print(f"✅ 模型已加载")
    
    # 验证输出一致
    model2.eval()
    with torch.no_grad():
        out2 = model2(src, trg)
    
    assert torch.allclose(out1, out2, atol=1e-5)
    print(f"✅ 保存/加载后输出一致")
    
    # 清理
    import os
    os.remove("test_transformer.pth")
    print(f"✅ 测试 8 通过!\n")


# ============ 运行所有测试 ============
if __name__ == "__main__":
    print("\n" + "🚀"*30)
    print("开始运行 Transformer 测试套件")
    print("🚀"*30 + "\n")
    
    tests = [
        test_transformer_basic,
        test_transformer_with_padding,
        test_transformer_gradient_flow,
        test_transformer_different_lengths,
        test_transformer_parameter_count,
        test_transformer_mask_values,
        test_transformer_inference_mode,
        test_transformer_save_load,  # ✅ 新增测试
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"\n❌ {test.__name__} 失败：{e}\n")
            failed += 1
        except Exception as e:
            print(f"\n❌ {test.__name__} 错误：{e}\n")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "="*60)
    print(f"测试总结：{passed} 通过，{failed} 失败")
    print("="*60)
    
    if failed == 0:
        print("\n" + "✅"*30)
        print("所有测试通过！Transformer 实现正确！")
        print("✅"*30 + "\n")
    else:
        print(f"\n⚠️ 有 {failed} 个测试失败，请检查代码\n")