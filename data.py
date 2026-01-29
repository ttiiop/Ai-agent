import pandas as pd
import random

# ==========================================
# 1. 定义数据构成元素 (国内SaaS/电商场景)
# ==========================================

products = ["支付接口", "后台管理面板", "登录系统", "数据导出功能", "手机App", "云存储服务"]

# --- 类别 A: 普通咨询/反馈 (Label = 0, AI自动回) ---
neutral_templates = [
    "请问{product}的账单地址在哪里修改？",
    "我在访问{product}文档页面时遇到了404错误。",
    "你们有关于新版{product}的使用教程吗？",
    "这就只是问一下，{product}的维护大概什么时候结束？",
    "我想给我的{product}套餐增加几个子账号，怎么操作？",
    "今天感觉{product}加载有点慢，反馈一下。",
    "在哪里可以找到{product}的API密钥？",
    "{product}支持夜间模式吗？眼睛看着有点累。",
    "我忘记了{product}的登录密码，麻烦发个重置邮件。",
    "新版的{product}界面看着挺清爽的，还可以。"
]

# --- 类别 B: 愤怒/紧急/投诉 (Label = 1, 需要人工介入) ---
# 包含：威胁投诉、甚至带有脏字（模拟真实）、法律警告
angry_templates = [
    "这已经是今天第三次{product}崩溃了！再修不好我就退款！",
    "因为你们的{product}故障，我今天损失了几万块！必须赔偿！",
    "你们的客服是机器人吗？车轱辘话来回说，{product}到底能不能用？",
    "如果中午之前{product}还不能恢复，我就直接去工信部投诉你们。",
    "我要找你们经理！现在的{product}根本没法用，简直是诈骗！",
    "由于{product}无法支付，客户都在骂我们，这是重大生产事故！",
    "为什么{product}莫名其妙扣了我三倍的钱？马上解释！",
    "{product}把我的数据弄丢了？等着收律师函吧。",
    "更新完{product}之后所有功能都废了，你们上线前不测试的吗？",
    "垃圾服务，{product}永远在转圈圈，浪费我时间。"
]

# --- 类别 C: 高难度“中文反讽/阴阳怪气” (Label = 1) ---
# 这是中文NLP最难的地方，也是你的加分项。
# 这种话没有脏字，但比脏话更伤人，AI很容易误判为“表扬”。
sarcastic_templates = [
    "呵呵，你们的{product}更新得真棒，现在连登录都登不上了，真厉害。",
    "哇，发个工单三天不回，这{product}的服务效率真是感人啊。",
    "恭喜你们成功把好用的{product}改得完全没法用了，佩服佩服。",
    "就这？这就是你们宣传的{product}99.99%稳定性？笑死人了。",
    "你们的{product}不仅收费贵，Bug还特别多，真是良心企业呢。",
    "太感谢了，用了你们的{product}，我今天的活儿一点都没干完。",
    "牛逼啊，{product}又挂了，你们运维是还在过年吗？",
    "真是个天才设计，{product}的导出按钮藏得比宝藏还深。"
]

# ==========================================
# 2. 数据生成引擎
# ==========================================

data_list = []


def generate_samples(templates, label, count):
    generated = []
    for _ in range(count):
        prod = random.choice(products)
        text = random.choice(templates).format(product=prod)

        # 增加中文特有的噪声
        if random.random() < 0.1:
            text = text.replace("，", " ")  # 去掉标点
        if random.random() < 0.1:
            text = text + " [图片]"  # 模拟带有图片的输入

        generated.append({"text": text, "label": label})
    return generated


# 生成数据分布：
# 200条普通数据 (Label 0)
data_list.extend(generate_samples(neutral_templates, 0, 200))

# 100条愤怒数据 (Label 1)
data_list.extend(generate_samples(angry_templates, 1, 100))

# 50条高难度阴阳怪气数据 (Label 1)
data_list.extend(generate_samples(sarcastic_templates, 1, 50))

# ==========================================
# 3. 混洗并保存
# ==========================================

df = pd.DataFrame(data_list)
# 打乱顺序
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 保存文件
file_name = "chinese_support_data.csv"
df.to_csv(file_name, index=False, encoding='utf-8-sig')  # 加上sig防止Excel打开乱码

print(f"✅ 成功生成中文高难度数据集: {file_name}")
print(f"📊 总数据量: {len(df)} 条")
print(f"🔥 数据分布:\n{df['label'].value_counts()}")
print("\n👀 预览前 5 条:")
print(df.head())

# 打印反讽样本验证
print("\n💡 中文阴阳怪气样本示例:")
print(df[df['text'].str.contains("呵呵")].iloc[0]['text'])