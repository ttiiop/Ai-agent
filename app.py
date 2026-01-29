import streamlit as st
import time
import uuid
# 引入 HumanMessage 以修复 'tuple' 报错
from langchain_core.messages import HumanMessage
# 从后端导入
from agent_graph import app, USER_DB

# ==========================================
# 页面配置
# ==========================================
st.set_page_config(
    page_title="企业级智能客服中台",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
    .reportview-container { background: #f0f2f6 }
    .sidebar .sidebar-content { background: #ffffff }
    div.stButton > button:first-child { background-color: #0068c9; color: white; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# Session State 初始化
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "user_id" not in st.session_state:
    st.session_state.user_id = "USER_VIP"
if "debug_info" not in st.session_state:
    st.session_state.debug_info = {}

# ==========================================
# 侧边栏：控制台
# ==========================================
with st.sidebar:
    st.header("⚙️ 调试控制台")

    selected_user = st.selectbox(
        "模拟用户身份",
        options=["USER_VIP", "USER_001"],
        format_func=lambda x: f"{x} ({USER_DB[x]['type']})"
    )
    st.session_state.user_id = selected_user

    st.divider()

    st.subheader("🔍 实时状态监测")
    if st.session_state.debug_info:
        info = st.session_state.debug_info

        sentiment = info.get("sentiment", "UNKNOWN")
        if sentiment == "angry":
            st.error(f"🔥 用户情绪: ANGRY (高危)")
        elif sentiment == "normal":
            st.success(f"🙂 用户情绪: NORMAL")

        st.metric("对话轮数 (Memory)", info.get("memory_len", 0))
        st.info(f"🚦 路由路径: {info.get('route', 'Waiting...')}")

    st.divider()
    if st.button("🧹 清除记忆/重置会话"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.debug_info = {}
        st.rerun()

# ==========================================
# 主聊天界面
# ==========================================
st.title("🛡️ Self-Healing Customer Support Agent")
st.caption("Architecture: PyTorch (Sentiment) + LangGraph (Workflow) + RAG + Critic + Guardrails")

# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 处理用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 1. 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. 调用 Agent
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("⏳ Agent 正在思考 (多级风控审核中)...")
        full_response = ""

        # 构造输入
        inputs = {
            "messages": [HumanMessage(content=prompt)],
            "user_id": st.session_state.user_id,
            "sentiment": ""
        }
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        # 流式输出
        debug_data = {}
        try:
            for event in app.stream(inputs, config=config):
                for key, value in event.items():
                    # 捕获感知层
                    if key == "perception":
                        debug_data["sentiment"] = value.get("sentiment")
                        debug_data["route"] = "Crisis Flow" if value.get("sentiment") == "angry" else "Standard Flow"

                    # 捕获最终消息
                    if "messages" in value:
                        final_msg = value["messages"][-1]
                        if hasattr(final_msg, "content"):
                            full_response = final_msg.content

            # 更新侧边栏
            debug_data["memory_len"] = len(st.session_state.messages) + 1
            st.session_state.debug_info = debug_data

            if full_response:
                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                st.rerun()
            else:
                message_placeholder.warning("⚠️ Agent 未返回内容，请检查后台日志")

        except Exception as e:
            st.error(f"系统发生错误: {str(e)}")