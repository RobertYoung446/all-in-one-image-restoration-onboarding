"""同一GT像素组完整留出；保留原始配对图和固定测试集。"""
def close_holdout_groups(train,held):
    reserved={r['GT像素SHA256'] for r in held}
    moved=[r for r in train if r['GT像素SHA256'] in reserved]
    remaining=[r for r in train if r['GT像素SHA256'] not in reserved]
    if not remaining: raise ValueError('低光分组后训练集为空，不能继续训练')
    return remaining,held+moved,moved
