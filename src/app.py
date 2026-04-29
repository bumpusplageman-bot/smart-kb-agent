"""Gradio Web UI for Smart-KB-Agent."""

from __future__ import annotations

import os
import tempfile

import gradio as gr

from .agent import KBAgent

# Global agent instance
_agent: KBAgent | None = None


def get_agent() -> KBAgent:
    global _agent
    if _agent is None:
        config_path = os.getenv("KB_CONFIG", "configs/config.yaml")
        _agent = KBAgent(config_path=config_path)
    return _agent


def chat_handler(
    message: str,
    history: list[list[str]],
    session_id: str,
) -> tuple[str, str]:
    """Handle chat messages."""
    agent = get_agent()
    if not session_id:
        import uuid
        session_id = str(uuid.uuid4())

    response = agent.chat(message, session_id=session_id)

    answer = response.answer
    if response.sources:
        answer += "\n\n---\n**参考来源：**\n"
        for i, src in enumerate(response.sources, 1):
            filename = os.path.basename(src)
            answer += f"{i}. `{filename}`\n"

    return answer, session_id


def upload_handler(files: list[str]) -> str:
    """Handle document uploads."""
    agent = get_agent()
    total_chunks = 0

    for file_path in files:
        try:
            chunks = agent.ingest(file_path)
            total_chunks += chunks
        except Exception as e:
            return f"导入失败：{e}"

    return (
        f"成功导入 {len(files)} 个文档，"
        f"生成 {total_chunks} 个文本块，"
        f"知识库共 {agent.retriever.total_chunks} 个块。"
    )


def build_ui() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(
        title="Smart-KB-Agent",
        theme=gr.themes.Soft(),
        css="""
        .header { text-align: center; margin-bottom: 20px; }
        .status { font-size: 14px; color: #666; }
        """,
    ) as app:
        gr.Markdown(
            """
            # 🤖 Smart-KB-Agent
            ### AI 驱动的智能知识库问答系统
            上传文档，然后开始提问。支持 PDF、Markdown、TXT、DOCX 格式。
            """,
            elem_classes="header",
        )

        session_state = gr.State("")

        with gr.Row():
            # Left panel: Document management
            with gr.Column(scale=1):
                gr.Markdown("### 📚 知识库管理")
                file_upload = gr.File(
                    label="上传文档",
                    file_count="multiple",
                    file_types=[".pdf", ".md", ".txt", ".docx"],
                )
                upload_btn = gr.Button("导入知识库", variant="primary")
                upload_status = gr.Textbox(
                    label="导入状态",
                    interactive=False,
                    elem_classes="status",
                )

                upload_btn.click(
                    upload_handler,
                    inputs=[file_upload],
                    outputs=[upload_status],
                )

            # Right panel: Chat
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="对话",
                    height=480,
                    show_copy_button=True,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        label="输入问题",
                        placeholder="请输入你的问题...",
                        scale=4,
                        show_label=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)

                clear_btn = gr.Button("清空对话")

                def respond(message, history, session_id):
                    answer, session_id = chat_handler(message, history, session_id)
                    history.append([message, answer])
                    return "", history, session_id

                send_btn.click(
                    respond,
                    inputs=[msg_input, chatbot, session_state],
                    outputs=[msg_input, chatbot, session_state],
                )
                msg_input.submit(
                    respond,
                    inputs=[msg_input, chatbot, session_state],
                    outputs=[msg_input, chatbot, session_state],
                )
                clear_btn.click(lambda: ([], ""), outputs=[chatbot, session_state])

    return app


def main():
    """Launch the Web UI."""
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_api=False,
    )


if __name__ == "__main__":
    main()
