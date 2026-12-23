#!/usr/bin/env python3
"""推送到 GitHub：代理不可用时自动切换直连（不修改 git config / 系统代理）。

用法：
    python scripts/push_github.py [--repo PATH] [--branch main] [--timeout 45]
                                  [--retries 3] [--retry-delay 2] [--dry-run]

策略：
    1. 从 HTTPS_PROXY / HTTP_PROXY 读取代理地址，先做 1.5s TCP 探测；
    2. 代理端口不通 → 直接走直连；
    3. 代理端口通 → 先走代理；若代理返回 502 / 推送失败 → 自动清代理环境变量直连兜底；
    4. 直连偶尔能通，因此按 --retries 限次重试（每次间隔 --retry-delay 秒）；
    5. 两条路径都失败 → 打印诊断并以非 0 退出码结束。
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

PROXY_KEYS = (
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY",
    "https_proxy", "http_proxy", "all_proxy",
)


def proxy_endpoint(env: dict[str, str]) -> tuple[str, int] | None:
    raw = (
        env.get("HTTPS_PROXY") or env.get("https_proxy")
        or env.get("HTTP_PROXY") or env.get("http_proxy")
    )
    if not raw:
        return None
    u = urlparse(raw if "://" in raw else "http://" + raw)
    if not u.hostname:
        return None
    return u.hostname, u.port or (443 if u.scheme == "https" else 80)


def port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def direct_env(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k not in PROXY_KEYS}


def run_push(repo: str, branch: str, env: dict[str, str], timeout: int,
             label: str, direct: bool, dry_run: bool) -> bool:
    cmd = ["git", "-C", repo]
    if direct:
        # 同时清掉 git config 中可能残留的 http.proxy/https.proxy
        cmd += ["-c", "http.proxy=", "-c", "https.proxy="]
    cmd += ["push", "-u", "origin", branch]
    if dry_run:
        print(f"[{label}] (dry-run) {' '.join(cmd)}", flush=True)
        return True
    print(f"[{label}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd, env=env, capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        print(f"[{label}] 超时（>{timeout}s）", flush=True)
        return False
    out = ((p.stdout or "") + (p.stderr or "")).strip()
    tail = "\n".join(out.splitlines()[-8:])
    status = "OK" if p.returncode == 0 else f"FAIL(exit={p.returncode})"
    print(f"[{label}] {status}，耗时 {time.perf_counter() - t0:.1f}s", flush=True)
    if tail:
        print(tail, flush=True)
    return p.returncode == 0


def run_push_retries(repo: str, branch: str, env: dict[str, str], timeout: int,
                     label: str, direct: bool, dry_run: bool,
                     retries: int, delay: float) -> bool:
    attempts = max(1, retries)
    for i in range(1, attempts + 1):
        tag = label if attempts == 1 else f"{label}#{i}/{attempts}"
        if run_push(repo, branch, env, timeout, tag, direct, dry_run):
            return True
        if dry_run or i == attempts:
            break
        print(f"[{label}] 第 {i}/{attempts} 次失败，{delay:.1f}s 后重试", flush=True)
        time.sleep(delay)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="代理不可用时自动直连推送 GitHub（直连限次重试）")
    ap.add_argument("--repo", default=".", help="仓库路径（默认当前目录）")
    ap.add_argument("--branch", default="main", help="分支名（默认 main）")
    ap.add_argument("--timeout", type=int, default=25, help="每次推送超时秒数（默认 25）")
    ap.add_argument("--retries", type=int, default=3,
                    help="直连失败后的最大尝试次数（默认 3，应对不稳定网络）")
    ap.add_argument("--retry-delay", type=float, default=2.0,
                    help="直连两次尝试之间的等待秒数（默认 2.0）")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令，不实际推送")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    env = os.environ.copy()
    ep = proxy_endpoint(env)

    if ep:
        host, port = ep
        alive = port_open(host, port)
        print(f"代理探测 {host}:{port} -> {'可用' if alive else '不可用'}", flush=True)
        if alive:
            print("[代理] 先尝试走代理推送", flush=True)
            if run_push(repo, args.branch, env, args.timeout, "proxy", False, args.dry_run):
                return 0
            print("[切换] 代理推送失败，自动切换到直连", flush=True)
        else:
            print("[切换] 代理未连接，自动直连推送", flush=True)
    else:
        print("未配置代理，直接走直连推送", flush=True)

    if run_push_retries(repo, args.branch, direct_env(env), args.timeout, "direct",
                        True, args.dry_run, args.retries, args.retry_delay):
        return 0

    print("代理与直连均失败：请检查网络或代理状态后重试。", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
