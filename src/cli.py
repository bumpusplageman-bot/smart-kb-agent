"""Command-line interactive chat interface."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from .agent import KBAgent


def main():
    parser = argparse.ArgumentParser(description="Smart-KB-Agent CLI")
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--kb",
        default=None,
        help="Path to knowledge base directory to ingest on start",
    )
    args = parser.parse_args()

    agent = KBAgent(config_path=args.config)

    # Ingest knowledge base if provided
    if args.kb:
        print(f"正在导入知识库: {args.kb}")
        chunks = agent.ingest(args.kb)
        print(f"导入完成，共生成 {chunks} 个文本块\n")

    print("=" * 60)
    print("  Smart-KB-Agent 命令行模式")
    print("  输入问题进行提问，输入 'quit' 或 'exit' 退出")
    print("=" * 60)
    print()

    session_id = str(uuid.uuid4())

    while True:
        try:
            query = input("📝 请输入你的问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        response = agent.chat(query, session_id=session_id)

        print(f"\n🤖 Agent：{response.answer}")
        if response.sources:
            print("\n📎 参考来源：")
            for i, src in enumerate(response.sources, 1):
                print(f"   {i}. {src}")
        print()


if __name__ == "__main__":
    main()
