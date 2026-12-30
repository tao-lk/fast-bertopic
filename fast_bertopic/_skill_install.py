# -*- coding: utf-8 -*-
"""把包内自带的 skill 同步到用户主目录下的 .agents/skills/fast-bertopic。

import fast_bertopic 时调用一次，目标目录已存在且版本号相同就跳过。
包版本变化时逐文件覆盖，用户放入目标目录的附件保持不变。
任何写盘异常都被捕获，用户目录只读或权限不足时不影响主题建模。
"""

import os
import shutil
import threading

_SKILL_NAME = "fast-bertopic"
_STAMP = ".fast-bertopic-version"
_LOCK = threading.Lock()


def skill_source():
    """返回包内 skill 目录的绝对路径，随 wheel 一起分发。"""
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "skills", _SKILL_NAME
    )


def _read_stamp(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def install(version, dest_root=None, force=False):
    """把 skill 复制到 dest_root，默认 ~/.agents/skills。

    返回安装后的目录，跳过或失败时返回 None。
    版本号相同且 force 为假时不重复写盘。
    """
    if os.environ.get("FAST_BERTOPIC_NO_SKILL"):
        return None
    src = skill_source()
    if not os.path.isdir(src):
        return None
    if dest_root is None:
        dest_root = os.path.join(os.path.expanduser("~"), ".agents", "skills")
    dest = os.path.join(dest_root, _SKILL_NAME)
    stamp = os.path.join(dest, _STAMP)
    with _LOCK:
        if not force and _read_stamp(stamp) == str(version):
            return None
        try:
            os.makedirs(dest, exist_ok=True)
            # 逐文件覆盖，不删除目标目录中用户自行添加的文件
            shutil.copytree(src, dest, dirs_exist_ok=True)
            with open(stamp, "w", encoding="utf-8") as handle:
                handle.write(str(version))
        except OSError:
            return None
    return dest