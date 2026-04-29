"""Document ingestion entry point."""

from __future__ import annotations

import argparse
import sys

from .agent import KBAgent


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a document file or directory",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    print(f"初始化 Agent...")
    agent = KBAgent(config_path=args.config)

    print(f"正在导入文档: {args.input}")
    try:
        chunks = agent.ingest(args.input)
        print(f"导入完成！")
        print(f"  - 生成文本块数: {chunks}")
        print(f"  - 知识库总块数: {agent.retriever.total_chunks}")
    except Exception as e:
        print(f"导入失败: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
