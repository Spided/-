#!/usr/bin/env python3
"""
从 Hugging Face Hub 下载模型仓库到本地目录（与 snapshot_download 行为一致）。

示例：
  python download_hf_models.py --repo google/gemma-2-9b-it --dest ./gemma2-9b-it-bf16
  python download_hf_models.py --preset gemma-base
  python download_hf_models.py --preset all

Gemma 等受限模型需先在网页同意条款，并设置环境变量 HF_TOKEN 或使用 --token。
"""

from __future__ import annotations

import argparse
import os
import sys


# 与 lora.ipynb 中本地目录命名对齐的预设（repo 为 Hub 上的公开/你有权访问的 ID）
PRESETS: dict[str, tuple[str, str]] = {
    "gemma-base": ("google/gemma-2-9b-it", "./gemma2-9b-it-bf16"),
    "ettin": ("jhu-clsp/ettin-encoder-1b", "./ettin-encoder-1b-cv943"),
    "modernbert": ("answerdotai/ModernBERT-large", "./modernbert-large-cv938"),
}


def _download(repo_id: str, dest: str, token: str | None, revision: str | None) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        print("请先安装: pip install huggingface_hub", file=sys.stderr)
        raise SystemExit(1) from e

    os.makedirs(dest, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=dest,
        local_dir_use_symlinks=False,
        token=token,
        revision=revision,
        resume_download=True,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Hugging Face 下载模型到指定文件夹")
    parser.add_argument(
        "--repo",
        "-r",
        help="Hub 仓库 ID，例如 google/gemma-2-9b-it",
    )
    parser.add_argument(
        "--dest",
        "-d",
        help="本地保存目录（不存在会创建）",
    )
    parser.add_argument(
        "--preset",
        "-p",
        choices=list(PRESETS.keys()) + ["all"],
        help="使用预设 repo+目录；all 表示依次下载全部预设",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="可选：分支名 / tag / commit hash",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="可选：访问令牌；默认读取环境变量 HF_TOKEN 或已登录的 huggingface-cli 缓存",
    )

    args = parser.parse_args()
    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    jobs: list[tuple[str, str]] = []
    if args.preset == "all":
        jobs = list(PRESETS.values())
    elif args.preset:
        jobs = [PRESETS[args.preset]]
    elif args.repo and args.dest:
        jobs = [(args.repo, args.dest)]
    else:
        parser.print_help()
        print(
            "\n请指定：(--repo 与 --dest) 或 --preset <名称> 或 --preset all",
            file=sys.stderr,
        )
        raise SystemExit(2)

    for repo_id, dest in jobs:
        print(f"下载 {repo_id} -> {os.path.abspath(dest)} ...")
        out = _download(repo_id, dest, token, args.revision)
        print(f"完成: {out}")


if __name__ == "__main__":
    main()
