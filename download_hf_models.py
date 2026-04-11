#!/usr/bin/env python3
"""
从 Hugging Face Hub 下载模型仓库到本地目录。

示例：
  python download_hf_models.py --repo google/gemma-2-9b-it --dest ./gemma2-9b-it-bf16
  python download_hf_models.py --preset gemma-base
  python download_hf_models.py --preset all

Gemma 等为「gated」模型，必须同时满足：
  1) 浏览器打开模型页点击同意使用条款（例如 google/gemma-2-9b-it）
  2) 使用可访问 gated 仓库的令牌：若用「细粒度 Fine-grained」Token，需在
     https://huggingface.co/settings/tokens 中勾选「访问公共 gated 仓库」；
     或改用「Classic」Read 令牌，再 export HF_TOKEN=hf_...

国内/AutoDL 等若直连 huggingface.co 失败（Network is unreachable），请先设置镜像再运行：
  export HF_ENDPOINT=https://hf-mirror.com
  或: python download_hf_models.py --endpoint https://hf-mirror.com --preset all
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


# 与 lora.ipynb 中本地目录命名对齐的预设（repo 为 Hub 上的公开/你有权访问的 ID）
PRESETS: dict[str, tuple[str, str]] = {
    "gemma-base": ("google/gemma-2-9b-it", "./gemma2-9b-it-bf16"),
    "ettin": ("jhu-clsp/ettin-encoder-1b", "./ettin-encoder-1b-cv943"),
    "modernbert": ("answerdotai/ModernBERT-large", "./modernbert-large-cv938"),
}


def _dir_has_weight_files(root: str) -> bool:
    """检查是否存在常见权重文件（避免 Hub 不可达时 snapshot_download 仍返回路径导致误报成功）。"""
    p = Path(root)
    if not p.is_dir():
        return False
    for f in p.rglob("*"):
        if not f.is_file():
            continue
        if f.suffix == ".safetensors" or f.name == "pytorch_model.bin":
            return True
    return False


def _preflight_repo(repo_id: str, token: str | None, revision: str | None) -> None:
    """访问 Hub 校验网络与权限；失败则直接退出并给出镜像提示。"""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi()
    try:
        api.repo_info(repo_id, repo_type="model", revision=revision, token=token)
    except HfHubHTTPError as e:
        print(f"[错误] 无法访问仓库 {repo_id}: {e}", file=sys.stderr)
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None) if resp is not None else None
        if code == 403 or _is_forbidden_gated(str(e)):
            _print_gated_repo_help(repo_id)
        raise SystemExit(1) from e
    except OSError as e:
        _print_network_help(e)
        raise SystemExit(1) from e
    except Exception as e:
        _print_network_help(e)
        raise SystemExit(1) from e


def _print_gated_repo_help(repo_id: str) -> None:
    print(file=sys.stderr)
    print("检测到 403 / gated 仓库权限问题（常见于 Gemma）。请按顺序检查：", file=sys.stderr)
    print("  1) 浏览器登录 Hugging Face，打开模型页并同意条款，例如：", file=sys.stderr)
    print(f"     https://huggingface.co/{repo_id}", file=sys.stderr)
    print("  2) 令牌类型：", file=sys.stderr)
    print("     - 若使用「Fine-grained」细粒度 Token：", file=sys.stderr)
    print("       打开 https://huggingface.co/settings/tokens 编辑该 Token，", file=sys.stderr)
    print("       在权限中开启「Access to public gated repositories / 访问公共 gated 仓库」。", file=sys.stderr)
    print("     - 或新建「Classic」类型 Token（Read 即可），写入：", file=sys.stderr)
    print("         export HF_TOKEN=hf_你的classic令牌", file=sys.stderr)
    print("  3) 在服务器上执行 echo $HF_TOKEN 确认已导出的是**更新后**的令牌。", file=sys.stderr)
    print("  4) 使用镜像时，令牌仍由 Hugging Face 签发；镜像只转发请求，权限以 HF 账号为准。", file=sys.stderr)
    print(file=sys.stderr)


def _is_forbidden_gated(msg: str) -> bool:
    m = msg.lower()
    return (
        "403" in msg
        or "forbidden" in m
        or "gated" in m
        or "fine-grained" in m
        or "public gated" in m
    )


def _print_mirror_hint() -> None:
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print("当前使用的 Hub 地址:", ep, file=sys.stderr)
    print("若在国内云服务器（如 AutoDL），请先设置镜像后再运行，例如：", file=sys.stderr)
    print("  export HF_ENDPOINT=https://hf-mirror.com", file=sys.stderr)
    print("  python download_hf_models.py --preset all", file=sys.stderr)
    print("或一行：", file=sys.stderr)
    print("  HF_ENDPOINT=https://hf-mirror.com python download_hf_models.py --preset all", file=sys.stderr)
    print(file=sys.stderr)
    print("仍失败时请检查：代理、防火墙、HF_TOKEN（Gemma 需先接受模型条款）。", file=sys.stderr)


def _print_network_help(err: BaseException) -> None:
    print(f"[错误] 连接 Hugging Face 失败: {err}", file=sys.stderr)
    print(file=sys.stderr)
    _print_mirror_hint()


def _download(repo_id: str, dest: str, token: str | None, revision: str | None) -> str:
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError as e:
        print("请先安装: pip install -U huggingface_hub", file=sys.stderr)
        raise SystemExit(1) from e

    Path(dest).mkdir(parents=True, exist_ok=True)
    try:
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=dest,
            token=token,
            revision=revision,
        )
    except HfHubHTTPError as e:
        print(f"[错误] 下载失败 {repo_id}: {e}", file=sys.stderr)
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None) if resp is not None else None
        if code == 403 or _is_forbidden_gated(str(e)):
            _print_gated_repo_help(repo_id)
        raise SystemExit(1) from e
    except OSError as e:
        _print_network_help(e)
        raise SystemExit(1) from e
    except Exception as e:
        print(f"[错误] 下载失败 {repo_id}: {e}", file=sys.stderr)
        if _is_forbidden_gated(str(e)):
            _print_gated_repo_help(repo_id)
        else:
            _print_mirror_hint()
        raise SystemExit(1) from e
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 Hugging Face 下载模型到指定文件夹",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--repo", "-r", help="Hub 仓库 ID，例如 google/gemma-2-9b-it")
    parser.add_argument("--dest", "-d", help="本地保存目录")
    parser.add_argument(
        "--preset",
        "-p",
        choices=list(PRESETS.keys()) + ["all"],
        help="预设 repo+目录；all 为全部预设",
    )
    parser.add_argument("--revision", default=None, help="分支 / tag / commit")
    parser.add_argument(
        "--token",
        default=None,
        help="令牌；默认使用 HF_TOKEN / HUGGING_FACE_HUB_TOKEN 或 huggingface-cli 登录缓存",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Hub API 根 URL；不设则沿用环境变量 HF_ENDPOINT（默认官方）",
    )
    parser.add_argument(
        "--skip-weight-check",
        action="store_true",
        help="下载完成后不检查 .safetensors / pytorch_model.bin（仅含配置的仓库可用）",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="跳过访问 Hub 的预检（一般不建议）",
    )

    args = parser.parse_args()
    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint.rstrip("/")

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import get_token

        if not token:
            token = get_token()
    except Exception:
        pass

    jobs: list[tuple[str, str]] = []
    if args.preset == "all":
        jobs = list(PRESETS.values())
    elif args.preset:
        jobs = [PRESETS[args.preset]]
    elif args.repo and args.dest:
        jobs = [(args.repo, args.dest)]
    else:
        parser.print_help()
        print("\n请指定：(--repo 与 --dest) 或 --preset", file=sys.stderr)
        raise SystemExit(2)

    for repo_id, dest in jobs:
        dest_abs = os.path.abspath(dest)
        print(f"下载 {repo_id} -> {dest_abs} ...")
        if not args.skip_preflight:
            _preflight_repo(repo_id, token, args.revision)

        out = _download(repo_id, dest, token, args.revision)

        if not args.skip_weight_check and not _dir_has_weight_files(dest):
            print(
                f"[错误] 目录中未发现权重文件（*.safetensors 或 pytorch_model.bin）：{dest_abs}",
                file=sys.stderr,
            )
            print(
                "这通常表示未能从 Hub 拉取文件（网络不可达、403 gated 令牌无权限，或目录里只有 git 里的配置文件）。",
                file=sys.stderr,
            )
            print(file=sys.stderr)
            if "gemma" in repo_id.lower():
                _print_gated_repo_help(repo_id)
            else:
                _print_mirror_hint()
            raise SystemExit(1)

        print(f"完成: {out}")


if __name__ == "__main__":
    main()
