from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "lha"
_SERVICE_UNIT = _REPO_ROOT / "deploy" / "llama-server.service"
_PYTHON = str(_REPO_ROOT / ".venv" / "bin" / "python")
_MAIN = str(_REPO_ROOT / "main.py")
_SOAK = str(_REPO_ROOT / "benchmarks" / "bench_soak.py")


def _service_exec_tokens() -> list[str]:
    exec_line = next(
        line.removeprefix("ExecStart=").strip()
        for line in _SERVICE_UNIT.read_text(encoding="utf-8").splitlines()
        if line.startswith("ExecStart=")
    )
    tokens = shlex.split(exec_line)
    assert tokens[1] == "-m"
    return tokens


def _run_lha(
    args: Sequence[str],
    *,
    executable: Path = _SCRIPT,
    cwd: Path | None = None,
    dry_run: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if dry_run:
        env["LHA_DRY_RUN"] = "1"
    else:
        env.pop("LHA_DRY_RUN", None)
    return subprocess.run(
        [str(executable), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_dry_run(stdout: str) -> tuple[bool, list[str]]:
    lines = dict(line.split("=", 1) for line in stdout.strip().splitlines())
    assert set(lines) == {"NEEDS_LLAMA", "CMD"}
    assert lines["NEEDS_LLAMA"] in {"0", "1"}
    return lines["NEEDS_LLAMA"] == "1", shlex.split(lines["CMD"])


def _write_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _read_nul_argv(path: Path) -> list[str]:
    return path.read_bytes().rstrip(b"\x00").decode("utf-8").split("\x00")


def _wait_for_file(path: Path, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {path}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class _StubRepo:
    lha: Path
    bin_dir: Path
    python_bin: Path
    model_path: Path
    log_path: Path
    py_pid_file: Path
    py_ready_file: Path
    py_term_file: Path
    llama_pid_file: Path
    llama_argv_file: Path
    llama_term_file: Path

    def env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("LHA_DRY_RUN", None)
        env["PATH"] = f"{self.bin_dir}:{env.get('PATH', '')}"
        env["LHA_POLL_INTERVAL"] = "0.05"
        env["LHA_LLAMA_LOG"] = str(self.log_path)
        return env


def _make_stub_repo(
    tmp_path: Path,
    *,
    curl_responses: Sequence[str],
    python_rc: int = 0,
    python_wait_for_term: bool = False,
    llama_early_exit: bool = False,
) -> _StubRepo:
    lha = tmp_path / "scripts" / "lha"
    lha.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_SCRIPT, lha)
    lha.chmod(0o755)

    model_path = tmp_path / "models" / "llm" / "LFM3-1.7B-Q8_0.gguf"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"gguf")

    bin_dir = tmp_path / "bin"
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    curl_seq = state_dir / "curl_seq.txt"
    curl_idx = state_dir / "curl_idx.txt"
    curl_seq.write_text("\n".join(curl_responses) + "\n", encoding="utf-8")
    _write_exec(
        bin_dir / "curl",
        f"""#!/usr/bin/env bash
idx=0
[[ -f "{curl_idx}" ]] && idx="$(cat "{curl_idx}")"
echo $(( idx + 1 )) > "{curl_idx}"
line="$(sed -n "$(( idx + 1 ))p" "{curl_seq}")"
[[ -z "$line" ]] && line="$(tail -n 1 "{curl_seq}")"
printf '%s' "${{line%%:*}}"
exit "${{line##*:}}"
""",
    )

    py_pid = state_dir / "py.pid"
    py_ready = state_dir / "py.ready"
    py_term = state_dir / "py.term"
    python_bin = tmp_path / ".venv" / "bin" / "python"
    if python_wait_for_term:
        py_body = f"""#!/usr/bin/env bash
echo $$ > "{py_pid}"
sleep 30 &
sp=$!
trap 'kill "$sp" 2>/dev/null || true; echo term > "{py_term}"; exit 0' TERM
echo ready > "{py_ready}"
wait "$sp"
"""
    else:
        py_body = f"""#!/usr/bin/env bash
echo $$ > "{py_pid}"
exit {python_rc}
"""
    _write_exec(python_bin, py_body)

    llama_pid = state_dir / "llama.pid"
    llama_argv = state_dir / "llama.argv"
    llama_term = state_dir / "llama.term"
    llama_bin = tmp_path / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"
    if llama_early_exit:
        llama_body = f"""#!/usr/bin/env bash
echo $$ > "{llama_pid}"
echo "FATAL_LLAMA_OOM_MARKER"
exit 1
"""
    else:
        llama_body = f"""#!/usr/bin/env bash
echo $$ > "{llama_pid}"
printf '%s\\0' "$0" "$@" > "{llama_argv}"
sleep 30 &
sp=$!
trap 'kill "$sp" 2>/dev/null || true; echo term > "{llama_term}"; exit 0' TERM
wait "$sp"
"""
    _write_exec(llama_bin, llama_body)

    return _StubRepo(
        lha=lha,
        bin_dir=bin_dir,
        python_bin=python_bin,
        model_path=model_path,
        log_path=tmp_path / "logs" / "llama-server.log",
        py_pid_file=py_pid,
        py_ready_file=py_ready,
        py_term_file=py_term,
        llama_pid_file=llama_pid,
        llama_argv_file=llama_argv,
        llama_term_file=llama_term,
    )


def test_script_is_executable_and_valid_bash() -> None:
    assert _SCRIPT.is_file()
    assert os.access(_SCRIPT, os.X_OK)
    res = subprocess.run(["bash", "-n", str(_SCRIPT)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_symlink_resolves_repo_root_from_other_cwd(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    link = bin_dir / "lha"
    link.symlink_to(_SCRIPT)

    res = _run_lha(["dev-mobile"], executable=link, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    needs_llama, cmd = _parse_dry_run(res.stdout)
    assert needs_llama is True
    assert cmd == [_PYTHON, _MAIN, "--web", "--dev", "--debug"]


@pytest.mark.parametrize(
    ("mode", "expected_llama", "expected_cmd"),
    [
        ("dev-mobile", True, [_PYTHON, _MAIN, "--web", "--dev", "--debug"]),
        ("dev-all", True, [_PYTHON, _MAIN, "--dev", "--debug"]),
        ("dev-voice", True, [_PYTHON, _MAIN, "--no-web", "--dev", "--debug"]),
        ("dev-text", True, [_PYTHON, _MAIN, "--text", "--dev", "--debug"]),
        ("prod-mobile", True, [_PYTHON, _MAIN, "--web"]),
        ("prod-all", True, [_PYTHON, _MAIN]),
        ("prod-voice", True, [_PYTHON, _MAIN, "--no-web"]),
        ("stats", False, [_PYTHON, _MAIN, "--stats"]),
        ("dev-stats", False, [_PYTHON, _MAIN, "--stats", "--dev"]),
        ("soak", True, [_PYTHON, _SOAK, "--turns", "10"]),
    ],
)
def test_all_modes_resolve_exact_command_and_llama_flag(
    mode: str,
    expected_llama: bool,
    expected_cmd: list[str],
) -> None:
    res = _run_lha([mode])
    assert res.returncode == 0, res.stderr
    needs_llama, cmd = _parse_dry_run(res.stdout)
    assert needs_llama is expected_llama
    assert cmd == expected_cmd


@pytest.mark.parametrize(
    ("argv", "expected_llama", "expected_cmd"),
    [
        (
            ["dev-text", "--backend", "gemini"],
            False,
            [_PYTHON, _MAIN, "--text", "--dev", "--debug", "--backend", "gemini"],
        ),
        (
            ["prod-mobile", "--backend=gemini", "--tone", "sassy"],
            False,
            [_PYTHON, _MAIN, "--web", "--backend=gemini", "--tone", "sassy"],
        ),
        (
            ["dev-all", "--backend", "gemini", "--backend", "local"],
            True,
            [_PYTHON, _MAIN, "--dev", "--debug", "--backend", "gemini", "--backend", "local"],
        ),
        (
            ["dev-mobile", "--backend"],
            False,
            [_PYTHON, _MAIN, "--web", "--dev", "--debug", "--backend"],
        ),
        (
            ["dev-mobile", "--", "--backend", "gemini"],
            True,
            [_PYTHON, _MAIN, "--web", "--dev", "--debug", "--", "--backend", "gemini"],
        ),
        (
            ["prod-all", "--monthly-email"],
            False,
            [_PYTHON, _MAIN, "--monthly-email"],
        ),
        (
            ["prod-all", "--stats"],
            False,
            [_PYTHON, _MAIN, "--stats"],
        ),
        (
            ["stats", "--email", "--from-date", "2026-01-01"],
            False,
            [_PYTHON, _MAIN, "--stats", "--email", "--from-date", "2026-01-01"],
        ),
        (["soak", "--turns", "5"], True, [_PYTHON, _SOAK, "--turns", "5"]),
        (
            ["soak", "--turns=3", "--backend=gemini"],
            False,
            [_PYTHON, _SOAK, "--turns=3", "--backend=gemini"],
        ),
        (
            ["soak", "--skip-voice-models"],
            True,
            [_PYTHON, _SOAK, "--turns", "10", "--skip-voice-models"],
        ),
        (
            ["soak", "--", "--turns", "5"],
            True,
            [_PYTHON, _SOAK, "--turns", "10", "--", "--turns", "5"],
        ),
        (
            ["dev-mobile", "--help"],
            False,
            [_PYTHON, _MAIN, "--web", "--dev", "--debug", "--help"],
        ),
        (["prod-all", "-h"], False, [_PYTHON, _MAIN, "-h"]),
    ],
)
def test_passthrough_flags_and_llama_skip_detection(
    argv: list[str],
    expected_llama: bool,
    expected_cmd: list[str],
) -> None:
    res = _run_lha(argv)
    assert res.returncode == 0, res.stderr
    needs_llama, cmd = _parse_dry_run(res.stdout)
    assert needs_llama is expected_llama
    assert cmd == expected_cmd


@pytest.mark.parametrize("flag", ["help", "-h", "--help"])
def test_help_exits_zero(flag: str) -> None:
    res = _run_lha([flag], dry_run=False)
    assert res.returncode == 0
    assert "Usage: lha <mode>" in res.stdout
    for mode in ("dev-mobile", "prod-all", "stats", "dev-stats", "soak"):
        assert mode in res.stdout


@pytest.mark.parametrize("argv", [[], ["unknown-mode"]])
def test_missing_or_unknown_mode_exits_two(argv: list[str]) -> None:
    res = _run_lha(argv, dry_run=False)
    assert res.returncode == 2
    assert "Usage: lha <mode>" in res.stderr


def test_llama_flags_match_systemd_service() -> None:
    tokens = _service_exec_tokens()
    locked_flags = " ".join(tokens[3:])
    script_text = " ".join(_SCRIPT.read_text(encoding="utf-8").replace("\\\n", " ").split())
    assert locked_flags in script_text


def test_runtime_reuses_healthy_llama_via_exec(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path, curl_responses=("200:0",))
    proc = subprocess.Popen(
        [str(repo.lha), "dev-mobile"],
        env=repo.env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, stderr = proc.communicate(timeout=5)
    assert proc.returncode == 0, stderr
    assert not repo.llama_pid_file.exists()
    assert int(repo.py_pid_file.read_text(encoding="utf-8").strip()) == proc.pid
    assert "Reusing running llama-server on 127.0.0.1:8080" in stderr


def test_runtime_waits_for_warming_503_llama_and_reuses(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path, curl_responses=("503:0", "503:0", "200:0"))
    proc = subprocess.Popen(
        [str(repo.lha), "prod-mobile"],
        env=repo.env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, stderr = proc.communicate(timeout=5)
    assert proc.returncode == 0, stderr
    assert not repo.llama_pid_file.exists()
    assert int(repo.py_pid_file.read_text(encoding="utf-8").strip()) == proc.pid
    assert "is loading; waiting" in stderr
    assert "Reusing running llama-server on 127.0.0.1:8080" in stderr


def test_runtime_spawns_llama_matches_service_argv_and_cleans_up(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path, curl_responses=("000:7", "503:0", "200:0"), python_rc=7)
    res = subprocess.run(
        [str(repo.lha), "dev-text"],
        env=repo.env(),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert res.returncode == 7, res.stderr
    llama_argv = _read_nul_argv(repo.llama_argv_file)
    assert llama_argv[1] == "-m"
    assert llama_argv[2] == str(repo.model_path)
    assert llama_argv[3:] == _service_exec_tokens()[3:]
    assert repo.llama_term_file.exists()
    assert not _pid_alive(int(repo.llama_pid_file.read_text(encoding="utf-8").strip()))


def test_runtime_sigterm_stops_python_and_owned_llama(tmp_path: Path) -> None:
    repo = _make_stub_repo(
        tmp_path,
        curl_responses=("000:7", "200:0"),
        python_wait_for_term=True,
    )
    proc = subprocess.Popen(
        [str(repo.lha), "dev-all"],
        env=repo.env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_file(repo.py_ready_file)
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 143, stderr
    assert repo.py_term_file.exists()
    assert repo.llama_term_file.exists()
    assert not _pid_alive(int(repo.llama_pid_file.read_text(encoding="utf-8").strip()))


def test_runtime_sigint_reaches_real_python_and_stops_owned_llama(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path, curl_responses=("000:7", "200:0"))
    repo.python_bin.unlink()
    repo.python_bin.symlink_to(sys.executable)
    (tmp_path / "main.py").write_text(
        f"""import signal, time
from pathlib import Path

assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN
Path({str(repo.py_ready_file)!r}).write_text("ok", encoding="utf-8")
try:
    time.sleep(30)
except KeyboardInterrupt:
    Path({str(repo.py_term_file)!r}).write_text("int", encoding="utf-8")
    raise SystemExit(130)
""",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [str(repo.lha), "dev-text"],
        env=repo.env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_file(repo.py_ready_file)
        proc.send_signal(signal.SIGINT)
        _, stderr = proc.communicate(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 130, stderr
    assert repo.py_term_file.read_text(encoding="utf-8") == "int"
    assert repo.llama_term_file.exists()
    assert not _pid_alive(int(repo.llama_pid_file.read_text(encoding="utf-8").strip()))


def test_runtime_early_llama_exit_prints_log_tail_and_fails(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path, curl_responses=("000:7",), llama_early_exit=True)
    res = subprocess.run(
        [str(repo.lha), "dev-mobile"],
        env=repo.env(),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert res.returncode == 1
    assert "exited before becoming healthy" in res.stderr
    assert "FATAL_LLAMA_OOM_MARKER" in res.stderr
    assert not repo.py_pid_file.exists()


def test_runtime_missing_python_and_symlink_log_fail_fast(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path, curl_responses=("000:7",))
    repo.log_path.parent.mkdir(parents=True, exist_ok=True)
    repo.log_path.symlink_to(tmp_path / "outside.log")
    res = subprocess.run(
        [str(repo.lha), "dev-mobile"],
        env=repo.env(),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert res.returncode == 1
    assert "symlink" in res.stderr
    assert not repo.llama_pid_file.exists()

    repo.python_bin.unlink()
    res_py = subprocess.run(
        [str(repo.lha), "stats"],
        env=repo.env(),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert res_py.returncode == 1
    assert "Python venv not found" in res_py.stderr
