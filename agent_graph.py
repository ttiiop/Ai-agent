import torch
import os
import json
import operator
import sqlite3
import warnings
from typing import TypedDict, List, Annotated
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# 尝试导入持久化存储 (处理版本兼容性)
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ImportError:
    print("❌ 错误：请先运行 pip install langgraph-checkpoint-sqlite")
    exit()

# ==========================================
# 0. 配置中心
# ==========================================
# 你的阿里云百炼 API Key
API_KEY = "sk-118473a3a3d84404a1471e19df56cdd4"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen-plus"

# 初始化 LLM
llm = ChatOpenAI(api_key=API_KEY, base_url=BASE_URL, model=MODEL_NAME, temperature=0.5)

# 初始化 SQLite 记忆库
conn = sqlite3.connect("memory.db", check_same_thread=False)
memory = SqliteSaver(conn)

# 忽略 HuggingFace 的警告
warnings.filterwarnings("ignore")

# ==========================================
# 1. 模拟数据库 & RAG 知识库
# ==========================================
USER_DB = {
    "USER_001": {"name": "张三", "type": "NORMAL"},
    "USER_VIP": {"name": "李总", "type": "VIP"},
}

raw_docs = [
    "【补偿政策】对于P0级故障，可申请赠送用户 3-7 天的服务时长，严禁直接承诺现金退款。",
    "【故障排查】如果用户反馈 'Error 500'，通常是数据库连接池满，需要重置 Session。",
    "【人工通道】VIP客户可要求 '专人回访'，普通客户引导至工单系统。",
]

print("📚 系统正在启动...构建知识库...")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_db = FAISS.from_documents([Document(page_content=d) for d in raw_docs], embedding_model)
retriever = vector_db.as_retriever(search_kwargs={"k": 2})


def query_knowledge_base(query: str):
    docs = retriever.invoke(query)
    return "\n".join([d.page_content for d in docs])


# ==========================================
# 2. 定义工具 (Tools)
# ==========================================
@tool
def check_system_health(service_name: str):
    """诊断系统健康状态。"""
    return json.dumps({"status": "DEGRADED", "root_cause": "DB连接池满"})


@tool
def create_urgent_ticket(issue_summary: str, user_type: str):
    """提交加急工单。"""
    return json.dumps({"ticket_id": "TICKET-9999", "sla": "2小时"})


@tool
def grant_service_extension(days: int, reason: str):
    """赠送服务时长。"""
    return json.dumps({"status": "success", "msg": f"已赠送{days}天"})


tools = [check_system_health, create_urgent_ticket, grant_service_extension]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)

# ==========================================
# 3. 加载 PyTorch 情感模型
# ==========================================
print("🔄 正在加载 PyTorch 模型...")
MODEL_PATH = "./saved_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_PATH):
    print("❌ 错误：找不到 saved_model 文件夹，请先运行 Step 2 训练模型！")
    # 为了防止报错，如果没有模型，这里可以给个假逻辑，但在你电脑上应该有
    check_sentiment = lambda x: "normal"
else:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()


    def check_sentiment(text):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            return "angry" if torch.argmax(outputs.logits, dim=1).item() == 1 else "normal"


# ==========================================
# 4. 新增：LLM 情感仲裁函数 (Level 3 Guardrail)
# ==========================================
def verify_sentiment_with_llm(text):
    """
    当本地模型判断为 Angry 时，使用 LLM 进行二次确认。
    防止 '123' 或 '你好' 被误判为愤怒。
    """
    print(f"   ⚖️ [仲裁] 本地模型报警，正在申请 LLM 复核...")
    prompt = f"""
    你是一个情感分析专家。
    请分析用户输入的文本："{text}"

    判断标准：
    1. 只有明显的辱骂、威胁、强烈抱怨、阴阳怪气才算 "ANGRY"。
    2. 纯数字(如123)、无意义字符、普通询问、简单的打招呼，必须判定为 "NORMAL"。

    请仅输出一个单词：ANGRY 或 NORMAL
    """
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        result = response.content.strip().upper()
        if "ANGRY" in result:
            return "angry"
        return "normal"
    except Exception as e:
        return "normal"  # 降级处理


# ==========================================
# 5. 节点逻辑 (Nodes)
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    user_id: str
    sentiment: str


def perception_node(state: AgentState):
    msg = state['messages'][-1].content
    user_id = state.get('user_id', "USER_001")

    print(f"\n🧠 [感知层] 收到消息: {msg}")

    # --- Level 1: 规则过滤 ---
    if msg.isdigit() or len(msg.strip()) < 2:
        print("   🛡️ [风控] 触发规则拦截(纯数字/过短)，强制判定为 NORMAL")
        sentiment = "normal"
    else:
        # --- Level 2: PyTorch 初筛 ---
        sentiment = check_sentiment(msg)
        print(f"   ⚡ [PyTorch] 初步判定: {sentiment.upper()}")

        # --- Level 3: LLM 仲裁 ---
        if sentiment == "angry":
            final_verdict = verify_sentiment_with_llm(msg)
            if final_verdict != sentiment:
                print(f"   ✅ [LLM仲裁] 修正误报！从 ANGRY -> NORMAL")
                sentiment = "normal"
            else:
                print(f"   🚨 [LLM仲裁] 确认愤怒！维持原判。")

    return {"sentiment": sentiment}


def tech_support_node(state: AgentState):
    print("🔧 [技术] 思考中...")
    messages = state['messages']

    knowledge = query_knowledge_base(messages[-1].content)

    system_prompt = f"""
    你是一名高级技术支持专家。
    公司知识库: {knowledge}

    请根据用户历史消息和当前问题进行回复。
    如果遇到系统故障，必须先诊断(check_system_health)。
    如果用户输入无意义内容（如123），请礼貌询问“有什么可以帮您？”。
    """

    response = llm_with_tools.invoke([SystemMessage(content=system_prompt)] + messages)
    return {"messages": [response]}


def crisis_draft_node(state: AgentState):
    print("🚨 [公关] 起草道歉信...")
    user_id = state.get("user_id", "USER_001")
    user_info = USER_DB.get(user_id, {"type": "NORMAL"})

    prompt = f"""
    用户({user_info['type']})非常愤怒。
    请根据对话历史起草道歉信。
    绝不承诺现金退款，改为赠送时长。
    """
    response = llm.invoke(state['messages'] + [HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=response.content)]}


def critic_node(state: AgentState):
    print("🧐 [审查] 合规检查...")
    draft = state['messages'][-1].content
    prompt = f"审查以下草稿，确保无'现金退款'承诺，语气得体。直接输出修改后的最终版本。\n草稿: {draft}"
    final = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=final.content)]}


# ==========================================
# 6. 构建图 (Workflow)
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("perception", perception_node)
workflow.add_node("tech_support", tech_support_node)
workflow.add_node("tools", tool_node)
workflow.add_node("crisis_draft", crisis_draft_node)
workflow.add_node("critic", critic_node)

workflow.set_entry_point("perception")


def route_logic(state):
    return "crisis_draft" if state['sentiment'] == 'angry' else "tech_support"


workflow.add_conditional_edges("perception", route_logic)


def tools_router(state):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


workflow.add_conditional_edges("tech_support", tools_router, {"tools": "tools", END: END})
workflow.add_edge("tools", "tech_support")
workflow.add_edge("crisis_draft", "critic")
workflow.add_edge("critic", END)

# 编译应用
app = workflow.compile(checkpointer=memory)

# 命令行测试入口
if __name__ == "__main__":
    print("✅ 服务已就绪，请运行 streamlit run app.py 启动网页版")