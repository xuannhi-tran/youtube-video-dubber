"""Dub a YouTube video from a link: Chinese speech in, Vietnamese voice-over out.

    python dub.py https://www.youtube.com/watch?v=...
    python dub.py URL --max-seconds 120    # try only the first 2 minutes
    python dub.py URL --redo speech        # redo this stage and everything after it
    python dub.py URL --glossary-only      # prepare the job folder, then stop
    python dub.py URL --original-volume 0.04   # mix the original voice lower (0 = drop it); redoes only the last stage
    python dub.py URL --subs               # burn Vietnamese subtitles into a black bar under the video
    python dub.py URL --cleanup clips      # afterwards delete the voice clips and audio (or set CLEANUP in .env)
                                           # EXPORT_DIR in .env also copies the result to that folder

Each video gets its own folder, dub_jobs_output/<video id>/, and the result is
dub_jobs_output/<video id>/dub_output/dubbed.mp4. Finished stages are skipped on
a re-run, so after an interruption (or an LLM error) just run the same command.

Translation and speech run at the same time: speech.py starts reading blocks
as soon as pipeline.py has translated them.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import cleanup
import dub_block_builder as builder
import llm
import sync_copy
import thumbnail
import video_brief
from workdir import SCRIPT_DIR, replace_file


JOBS_DIR = SCRIPT_DIR / "dub_jobs_output"  # matches "*_output/" in .gitignore
STATE_FILE = "dub_state.json"
STATE_VERSION = 2  # 1 had the stages blocks, tts, fit and tts_fitted
REQUIRED_MODULES = {
    "yt_dlp": "yt-dlp",
    "faster_whisper": "faster-whisper",
    "vieneu": "vieneu",
    "httpx": "httpx",
}

# (name, what it does) in running order.
STAGES = [
    ("download", "download the video and extract its audio"),
    ("transcribe", "Whisper transcript + LLM translation"),
    ("speech", "shorten blocks that will not fit (LLM) and read them (VieNeu)"),
    ("assemble", "place the clips on the original timeline"),
    ("mux", "put the dub track into the video"),
]
STAGE_NAMES = [name for name, _ in STAGES]


# ---------------------------------------------------------
# Pure helpers (covered by run_local_checks)
# ---------------------------------------------------------

def safe_id(video_id):
    """A folder name that cannot escape JOBS_DIR."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", video_id.strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Cannot use {video_id!r} as a folder name")
    return cleaned


def forget_from(done, stage):
    """Stages still counted as done after redoing `stage` (it and later ones are dropped)."""
    cut = STAGE_NAMES.index(stage)
    return [name for name in done if name in STAGE_NAMES and STAGE_NAMES.index(name) < cut]


def done_prefix(done):
    """Finished stages, cut at the first unfinished one (a later stage built on
    an older run of an earlier stage would be stale)."""
    prefix = []
    for name in STAGE_NAMES:
        if name not in done:
            break
        prefix.append(name)
    return prefix


def reconcile_state(state, max_seconds):
    """Drop everything after the download when the time limit changed.

    The transcript depends on --max-seconds, so a different limit means redoing it.
    """
    done = state.get("done", [])
    done = done if isinstance(done, list) else []
    if state.get("version") != STATE_VERSION:
        # Older jobs: a finished one stays finished; otherwise keep what still applies.
        done = STAGE_NAMES if "mux" in done else [name for name in done if name in ("download", "transcribe")]
    done = done_prefix(done)
    if state.get("max_seconds") != max_seconds:
        done = forget_from(done, "transcribe")
    result = {"version": STATE_VERSION, "done": done, "max_seconds": max_seconds}
    if isinstance(state.get("mux_options"), dict):
        result["mux_options"] = state["mux_options"]
    return result


# What a video was last made with (subtitles, original volume): "Dịch lại" and later runs reuse it.
MUX_OPTIONS = ("subs", "original_volume", "sub_font", "sub_font_size", "sub_bar")


def apply_mux_options(args, saved):
    """Fill the mux options `args` leaves unset from `saved`; return what to remember now.

    --subs / --no-subs, --original-volume and the font options given on the command line win and
    are remembered; the others come from the video's earlier run.
    """
    saved = saved if isinstance(saved, dict) else {}
    if args.no_subs:
        args.subs = False
    for name in MUX_OPTIONS:
        if name == "subs":
            if not args.subs and not args.no_subs and saved.get("subs") is True:
                args.subs = True
        elif getattr(args, name) is None and saved.get(name) is not None:
            setattr(args, name, saved[name])
    return {name: getattr(args, name) for name in MUX_OPTIONS if getattr(args, name) not in (None, False)}


def missing_modules(available):
    """pip names of the modules in REQUIRED_MODULES that `available(module)` rejects."""
    return [package for module, package in REQUIRED_MODULES.items() if not available(module)]


def run_local_checks():
    assert safe_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert safe_id("../a b/c") == "a_b_c"
    try:
        safe_id("///")
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted an empty folder name")

    done = ["download", "transcribe", "speech"]
    assert forget_from(done, "speech") == ["download", "transcribe"]
    assert forget_from(done, "download") == []
    assert forget_from(["bogus", "download"], "transcribe") == ["download"]
    assert done_prefix(["download", "speech"]) == ["download"]
    assert done_prefix(["mux", "download"]) == ["download"]

    v = STATE_VERSION
    state = {"version": v, "done": done, "max_seconds": None}
    assert reconcile_state(state, None) == {"version": v, "done": done, "max_seconds": None}
    assert reconcile_state(state, 120) == {"version": v, "done": ["download"], "max_seconds": 120}
    assert reconcile_state({}, None) == {"version": v, "done": [], "max_seconds": None}
    assert reconcile_state({"done": "x"}, None)["done"] == []
    # Version 1 jobs: finished stays finished, unfinished keeps download + transcribe.
    old_done = ["download", "transcribe", "blocks", "tts", "fit", "tts_fitted", "assemble", "mux"]
    assert reconcile_state({"done": old_done, "max_seconds": None}, None)["done"] == STAGE_NAMES
    old_running = ["download", "transcribe", "blocks", "tts", "fit"]
    assert reconcile_state({"done": old_running, "max_seconds": None}, None)["done"] == ["download", "transcribe"]
    assert reconcile_state({"done": ["download", "assemble"], "max_seconds": None}, None)["done"] == ["download"]

    make_thumbnail(Path("no-such-job"), argparse.Namespace(no_thumbnail=True))  # skipped: touches nothing
    # yt-dlp and the "not a bot" check: cookies from .env or the command line, then other player clients.
    assert cookie_arguments(None, None, {}) == []
    assert cookie_arguments("chrome", None, {}) == [["--cookies-from-browser", "chrome"]]
    assert cookie_arguments(None, None, {"YT_COOKIES_FROM_BROWSER": " edge "}) == [["--cookies-from-browser", "edge"]]
    assert cookie_arguments("--exec", None, {}) == []   # an option is never taken for a browser name
    assert cookie_arguments(None, "/no/such/cookies.txt", {}) == []
    assert cookie_arguments(None, __file__, {"YT_COOKIES_FROM_BROWSER": "chrome"}) == [
        ["--cookies-from-browser", "chrome"], ["--cookies", __file__]]  # both: the file is the fallback
    assert is_bot_error("ERROR: [youtube] x: Sign in to confirm you\u2019re not a bot.") and not is_bot_error("HTTP 404")
    assert ytdlp_attempts([]) == [[], ALT_CLIENTS]
    assert ytdlp_attempts([["--cookies", "c.txt"]]) == [["--cookies", "c.txt"], ["--cookies", "c.txt"] + ALT_CLIENTS, ALT_CLIENTS]

    class Ran:
        def __init__(self, code, err="", out=""):
            self.returncode, self.stderr, self.stdout = code, err, out
    calls = []
    def fake_run(results):
        queue = list(results)
        def run(command, **options):
            calls.append(command)
            return queue.pop(0)
        return run
    bot = "ERROR: Sign in to confirm you\u2019re not a bot"
    base = ["py", "-m", "yt_dlp", "--no-playlist", "url"]
    assert run_ytdlp(base, [], True, run=fake_run([Ran(0, "", "{}")])).returncode == 0 and len(calls) == 1
    calls.clear()
    assert run_ytdlp(base, [], True, run=fake_run([Ran(1, bot), Ran(0)])).returncode == 0
    assert calls[1][3:5] == ALT_CLIENTS and calls[1][-1] == "url"
    calls.clear()
    chrome, cookie_file = ["--cookies-from-browser", "chrome"], ["--cookies", "c.txt"]
    last = run_ytdlp(base, [chrome], True, run=fake_run([Ran(1, bot), Ran(1, bot), Ran(1, bot)]))
    assert last.returncode == 1 and len(calls) == 3 and "--cookies-from-browser" not in calls[2]
    calls.clear()
    run_ytdlp(base, [chrome], True, run=fake_run([Ran(1, "ERROR: Could not copy Chrome cookie database"), Ran(0)]))
    assert len(calls) == 2 and calls[1][3:5] == ALT_CLIENTS  # unreadable browser: skip to no cookies
    calls.clear()
    dpapi = "ERROR: Failed to decrypt with DPAPI. See https://github.com/yt-dlp/yt-dlp/issues/10927"
    assert run_ytdlp(base, [chrome, cookie_file], True, run=fake_run([Ran(1, dpapi), Ran(0)])).returncode == 0
    assert calls[1][3:5] == cookie_file        # Chrome cannot be decrypted: the cookies file is next
    calls.clear()
    run_ytdlp(base, [chrome, cookie_file], True, run=fake_run([Ran(1, dpapi), Ran(1, bot), Ran(1, bot), Ran(0)]))
    assert [call[3:5] for call in calls] == [chrome, cookie_file, cookie_file, ALT_CLIENTS]
    assert calls[2][5:7] == ALT_CLIENTS
    calls.clear()
    assert run_ytdlp(base, [], True, run=fake_run([Ran(1, "ERROR: HTTP Error 404")])).returncode == 1 and len(calls) == 1
    assert BOT_HINT in failure_message("x", Ran(1, bot)) and BOT_HINT not in failure_message("x", Ran(1, "HTTP 404"))
    assert mux_volume_args(argparse.Namespace(original_volume=0.04)) == ["--original-volume", 0.04]
    quiet = dict(subs=False, sub_font=None, sub_font_size=None, sub_bar=None, redo=None, original_volume=None)
    assert mux_subs_args(argparse.Namespace(**quiet)) == []
    loud = argparse.Namespace(**{**quiet, "subs": True, "sub_font": "Tahoma", "sub_bar": 120})
    assert mux_subs_args(loud) == ["--subs", "--sub-font", "Tahoma", "--sub-bar", 120]
    # The options a video was made with come back on "Dịch lại" unless the command line says otherwise.
    again = argparse.Namespace(**{**quiet, "no_subs": False})
    kept = apply_mux_options(again, {"subs": True, "original_volume": 0.05, "sub_bar": 120})
    assert again.subs and again.original_volume == 0.05 and again.sub_bar == 120 and kept["subs"] is True
    changed = argparse.Namespace(**{**quiet, "no_subs": False, "original_volume": 0.1})
    assert apply_mux_options(changed, {"subs": True, "original_volume": 0.05})["original_volume"] == 0.1
    off = argparse.Namespace(**{**quiet, "no_subs": True})
    assert apply_mux_options(off, {"subs": True}) == {} and not off.subs
    assert apply_mux_options(argparse.Namespace(**{**quiet, "no_subs": False}), None) == {}
    assert reconcile_state({"version": v, "done": [], "max_seconds": None, "mux_options": {"subs": True}}, None)["mux_options"] == {"subs": True}
    assert stage_to_redo(argparse.Namespace(**quiet), STAGE_NAMES, True) is None
    assert stage_to_redo(loud, STAGE_NAMES, True) == "mux"
    assert stage_to_redo(loud, STAGE_NAMES, False) == "assemble"
    assert stage_to_redo(argparse.Namespace(**{**quiet, "original_volume": 0.1}), STAGE_NAMES, False) == "mux"
    assert stage_to_redo(argparse.Namespace(**{**quiet, "subs": True, "redo": "speech"}), STAGE_NAMES, True) == "speech"
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder)
        every = ["download", "transcribe", "speech", "assemble"]
        assert stage_for_missing_files(job, every + ["mux"]) is None
        results = job / "block_tts_duration_results_fitted.json"
        (job / "block_tts_output").mkdir()
        (job / "block_tts_output" / "block_001.wav").write_bytes(b"x")
        results.write_text(json.dumps([{"audio_file": "block_tts_output/block_001.wav"}]))
        assert clips_present(job)
        assert stage_for_missing_files(job, every) == "assemble"      # no dub_track, clips exist
        (job / "block_tts_output" / "block_001.wav").unlink()
        assert not clips_present(job)
        assert stage_for_missing_files(job, every) == "speech"        # nothing left: read the voice again
        assert stage_for_missing_files(job, every[:3]) == "speech"    # assemble pending, no clips
        (job / "dub_output").mkdir()
        (job / "dub_output" / "dub_track.wav").write_bytes(b"x")
        assert stage_for_missing_files(job, every) is None            # track present: mux alone is enough
        assert stage_for_missing_files(job, every[:2]) is None        # speech not done: nothing to restore
    assert missing_modules(lambda module: module != "vieneu") == ["vieneu"]
    assert missing_modules(lambda module: True) == []
    saved_voice = os.environ.get("TTS_VOICE_FEMALE")
    os.environ["TTS_VOICE_FEMALE"] = " ngoc_huyen "
    assert voice_for("female") == "ngoc_huyen" and voice_for("") is None and voice_for("auto") is None
    del os.environ["TTS_VOICE_FEMALE"]
    assert voice_for("female") is None  # no female voice set: TTS_VOICE stays
    if saved_voice is not None:
        os.environ["TTS_VOICE_FEMALE"] = saved_voice
    with tempfile.TemporaryDirectory() as folder:
        info = save_video_info(Path(folder), {"id": "a", "title": "标题", "channel": "c"}, "female")
        assert info["speaker"] == "female" and info["title"] == "标题"
        assert save_video_info(Path(folder), {"id": "a", "title": "标题"}, None)["speaker"] == "female"  # kept
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder)
        assert blocks_changed_after_speech(job) == []  # nothing read yet
        segments = [{"start": i * 6.0, "end": i * 6.0 + 5.5, "source_text": "句", "translated_text": f"Câu số {i}."}
                    for i in range(4)]
        (job / "dub_blocks.json").write_text(json.dumps(builder.build_blocks(segments)), encoding="utf-8")
        (job / "translated_segments.json").write_text(json.dumps(segments), encoding="utf-8")
        assert blocks_changed_after_speech(job) == []
        segments[2]["translated_text"] = "Câu đã sửa."
        (job / "translated_segments.json").write_text(json.dumps(segments), encoding="utf-8")
        changed = blocks_changed_after_speech(job)
        assert len(changed) == 1 and 3 in builder.build_blocks(segments)[changed[0] - 1]["segment_indices"]


# ---------------------------------------------------------
# Job folder and state
# ---------------------------------------------------------

def load_state(job, max_seconds):
    path = job / STATE_FILE
    state = {}
    if path.exists():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            print("Invalid job state file; starting this job from the beginning")
        if not isinstance(state, dict):
            state = {}
    return reconcile_state(state, max_seconds)


def save_state(job, state):
    path = job / STATE_FILE
    temporary_file = path.with_suffix(".json.tmp")
    temporary_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    replace_file(temporary_file, path)


# ---------------------------------------------------------
# Running things
# ---------------------------------------------------------

def preflight():
    problems = []
    for package in missing_modules(lambda module: importlib.util.find_spec(module) is not None):
        problems.append(f"Python package missing: pip install {package}")
    if shutil.which("ffmpeg") is None:
        problems.append("ffmpeg was not found on PATH")
    for role in ("translate", "fit", "review", "whole_review"):
        if role in ("review", "whole_review") and not llm.role_configured(role):
            continue  # the review passes are optional
        try:
            llm.settings(role=role)
        except (RuntimeError, ValueError) as error:
            problems.append(f"{error} (backend/.env)")
            continue
        problem = llm.check_local_server(role)
        if problem:
            problems.append(problem)
    workers = os.getenv("REVIEW_WORKERS")
    if workers and not (workers.isdigit() and 1 <= int(workers) <= 16):
        problems.append(f"REVIEW_WORKERS must be a whole number from 1 to 16, got {workers!r} (backend/.env)")
    timeout = (os.getenv("REVIEW_TIMEOUT") or "").strip()
    if timeout and not timeout.isdigit():
        problems.append(f"REVIEW_TIMEOUT must be a whole number of seconds (0 = no limit), got {timeout!r} (backend/.env)")
    try:
        cleanup.read_level(os.getenv("CLEANUP"))
    except ValueError as error:
        problems.append(f"{error} (backend/.env)")
    problem = sync_copy.settings_problem()
    if problem:
        problems.append(problem)
    try:
        import vieneu_engine  # reads TTS_DEVICE; does not load the voice model
        problem = vieneu_engine.device_problem()
    except ValueError as error:
        problem = f"{error} (backend/.env)"
    if problem:
        problems.append(problem)
    for role, stage in (("translate", "Translation"), ("fit", "Shortening")):
        prefix = llm.ROLE_PREFIXES[role]
        try:
            fallback = llm.fallback_settings(role)
        except (RuntimeError, ValueError) as error:
            problems.append(f"{error} ({prefix}FALLBACK_*, backend/.env)")
            fallback = None
        if fallback:
            problem = llm.check_local_server(role, fallback=True)
            if problem:  # only a warning: the main LLM may not run out
                print(f"Warning: the {stage.lower()} fallback is not ready. {problem}")
            else:
                print(f"{stage} falls back to {fallback[0]}:{fallback[1]} if the main LLM runs out of quota.")
    if problems:
        raise SystemExit("Cannot start:\n- " + "\n- ".join(problems))


def script_command(job, script, *script_args):
    environment = {
        **os.environ,
        "DUB_WORKDIR": str(job),
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
    }
    voice = voice_for(video_brief.load_info(job / "video_info.json")["speaker"])
    if voice:  # a female (or male) speaker gets the voice set for them in .env
        environment["TTS_VOICE"] = voice
    command = [sys.executable, str(SCRIPT_DIR / script), *map(str, script_args)]
    print(f"\n>>> {script} {' '.join(map(str, script_args))}".rstrip(), flush=True)
    return command, environment


def failed(script, code):
    return SystemExit(
        f"\n{script} failed (exit code {code}). "
        "Fix the problem and run the same command again: finished work is kept."
    )


def run_script(job, script, *script_args):
    """Run one pipeline script with its files redirected into the job folder."""
    command, environment = script_command(job, script, *script_args)
    result = subprocess.run(command, cwd=job, env=environment)
    if result.returncode != 0:
        raise failed(script, result.returncode)


def start_script(job, label, script, *script_args):
    """Start a script whose output lines are printed with `label` in front."""
    command, environment = script_command(job, script, *script_args)
    process = subprocess.Popen(
        command, cwd=job, env=environment, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )

    def relay():
        for line in process.stdout:
            print(f"{label} | {line.rstrip()}", flush=True)

    process.relay = threading.Thread(target=relay, daemon=True)
    process.relay.start()
    return process


def run_side_by_side(job, transcribe_args, on_translated):
    """pipeline.py and speech.py --follow at the same time.

    `on_translated` runs as soon as the translation succeeds; if either script
    fails, the other one is stopped.
    """
    # A stale file from an earlier run would look like a finished translation.
    (job / "translated_partial.json").unlink(missing_ok=True)
    translate = start_script(job, "translate", "pipeline.py", *transcribe_args)
    speech = start_script(job, "speech   ", "speech.py", "--follow")
    running = {"pipeline.py": translate, "speech.py": speech}
    try:
        while running:
            for script, process in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                process.relay.join()
                del running[script]
                if code != 0:
                    raise failed(script, code)
                if process is translate:
                    on_translated()
            time.sleep(0.5)
    finally:
        for process in running.values():
            process.terminate()
        for process in running.values():
            process.wait()
            process.relay.join()


def blocks_changed_after_speech(job):
    """Ids of the blocks speech.py read (dub_blocks.json) that differ from translated_segments.json,
    which pipeline.py patches after its whole-file review while speech is already reading."""
    read = read_json_file(job / "dub_blocks.json")
    segments = read_json_file(job / "translated_segments.json")
    if not isinstance(read, list) or not isinstance(segments, list):
        return []
    final = builder.build_blocks(segments)
    keys = ("start", "end", "translated_text", "segment_indices")
    before = {block.get("block_id"): [block.get(key) for key in keys] for block in read if isinstance(block, dict)}
    return [block["block_id"] for block in final if before.get(block["block_id"]) != [block[key] for key in keys]]


# YouTube often answers "Sign in to confirm you're not a bot". yt-dlp then needs the cookies of a browser
# that is signed in to YouTube (--cookies-from-browser) or a cookies.txt (--cookies), and sometimes a
# different player client. Settings: --yt-cookies-from-browser / --yt-cookies, else YT_COOKIES_FROM_BROWSER /
# YT_COOKIES_FILE in .env. Each yt-dlp call is tried with them, then with another player client, then
# (when cookies could not be used) without cookies.
BOT_MARKERS = ("not a bot", "confirm you", "sign in to confirm")
ALT_CLIENTS = ["--extractor-args", "youtube:player_client=tv,mweb"]
COOKIE_FAILURE_MARKERS = ("cookie", "keyring", "decrypt", "database is locked", "could not copy")
BOT_HINT = (
    "YouTube đang chặn vì nghĩ đây là bot. Cách xử lý: 1) cập nhật yt-dlp: pip install -U yt-dlp; "
    "2) đăng nhập YouTube trên Chrome/Edge rồi đặt YT_COOKIES_FROM_BROWSER=chrome (hoặc edge, firefox) trong .env "
    "(trên Windows phải đóng hẳn Chrome/Edge khi tải), hoặc chọn trình duyệt trong trang web; "
    "3) hoặc xuất cookies.txt rồi đặt YT_COOKIES_FILE=đường dẫn."
)


def is_bot_error(text):
    lowered = (text or "").lower()
    return any(marker in lowered for marker in BOT_MARKERS)


def cookie_arguments(browser=None, cookies_file=None, environ=None):
    """yt-dlp cookie options to try in turn (browser first, then cookies.txt), from the command line,
    else .env; [] when none. Both are kept: Chrome and Edge on Windows often cannot be decrypted
    (DPAPI / app-bound encryption), and the file then still works."""
    environ = os.environ if environ is None else environ
    browser = (browser or environ.get("YT_COOKIES_FROM_BROWSER") or "").strip()
    cookies_file = (cookies_file or environ.get("YT_COOKIES_FILE") or "").strip()
    sources = []
    if browser and not browser.startswith("-"):
        sources.append(["--cookies-from-browser", browser])
    if cookies_file:
        if Path(cookies_file).is_file():
            sources.append(["--cookies", cookies_file])
        else:
            print(f"YT_COOKIES_FILE {cookies_file!r} not found; going on without it.", flush=True)
    return sources


def ytdlp_attempts(sources):
    """The extra yt-dlp options to try in turn: each cookie source, then each with another player
    client, then no cookies."""
    attempts = [list(source) for source in sources] or [[]]
    attempts += [list(source) + ALT_CLIENTS for source in sources] or [list(ALT_CLIENTS)]
    if sources:
        attempts.append(list(ALT_CLIENTS))
    return attempts


def describe_attempt(extra):
    if "--cookies-from-browser" in extra:
        what = f"with the cookies of {extra[extra.index('--cookies-from-browser') + 1]}"
    elif "--cookies" in extra:
        what = "with the cookies file"
    else:
        what = "without cookies"
    return what + (" and another player client" if ALT_CLIENTS[-1] in extra else "")


def run_ytdlp(command, cookies, capture_output, run=subprocess.run, **options):
    """Run yt-dlp (`command` without options for cookies) until an attempt works; return the last result.

    Only a bot check, or a cookie source that cannot be read, starts the next attempt.
    stderr is always collected, shown after the run, and kept on the result.
    """
    result = None
    attempts = ytdlp_attempts(cookies)
    while attempts:
        extra = attempts.pop(0)
        full = command[:3] + extra + command[3:]
        result = run(full, stdout=subprocess.PIPE if capture_output else None, stderr=subprocess.PIPE,
                     text=True, encoding="utf-8", errors="replace", **options)
        if result.returncode == 0:
            return result
        error = (result.stderr or "").lower()
        unreadable = extra[:2] != ALT_CLIENTS[:2] and extra and any(marker in error for marker in COOKIE_FAILURE_MARKERS)
        if unreadable:  # this cookie source fails the same way every time: skip its other attempts
            attempts = [later for later in attempts if later[:2] != extra[:2]]
        if not (is_bot_error(error) or unreadable) or not attempts:
            break
        reason = ((result.stderr or "").strip().splitlines() or ["no message"])[-1][:160]
        print(f"yt-dlp failed ({reason}); trying again {describe_attempt(attempts[0])}...", flush=True)
    return result


def failure_message(what, result, show_error=True):
    text = (result.stderr or "").strip()
    message = f"{what}\n{text}" if text and show_error else what
    if is_bot_error(text):
        message += "\n" + BOT_HINT
    elif "sign in" in text.lower() or "private" in text.lower():
        message += "\nVideo này cần đăng nhập: dùng YT_COOKIES_FROM_BROWSER hoặc YT_COOKIES_FILE (xem README)."
    return message


def fetch_video(url, cookies=()):
    """(video id, yt-dlp's metadata) of the link: the title and description help the translation."""
    command = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--skip-download", "--dump-single-json", url]
    result = run_ytdlp(command, cookies, capture_output=True)
    try:
        data = json.loads(result.stdout) if result.returncode == 0 else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not data.get("id"):
        raise SystemExit(failure_message("yt-dlp could not read that link:", result))
    return safe_id(str(data["id"])), data


def save_video_info(job, data, speaker):
    """Write video_info.json (title, description, channel, speaker) for pipeline.py; return it."""
    path = job / "video_info.json"
    previous = video_brief.load_info(path)
    info = video_brief.info_from_ytdlp(data, speaker, previous)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def voice_for(speaker):
    """TTS_VOICE_FEMALE / TTS_VOICE_MALE from .env for a chosen speaker, else None (TTS_VOICE stays)."""
    if speaker not in video_brief.SPEAKERS:
        return None
    return (os.getenv(f"TTS_VOICE_{speaker.upper()}") or "").strip() or None


def download(url, job, max_height, cookies=()):
    video = job / "source.mp4"
    height = f"[height<={max_height}]"
    formats = (
        f"bv*{height}[vcodec^=avc1]+ba[ext=m4a]/"
        f"bv*{height}[ext=mp4]+ba[ext=m4a]/"
        f"b{height}/b"
    )
    command = [
        sys.executable, "-m", "yt_dlp", "--no-playlist",
        "-f", formats, "--merge-output-format", "mp4",
        "-o", str(job / "source.%(ext)s"), url,
    ]
    print("\n>>> yt-dlp", flush=True)
    result = run_ytdlp(command, cookies, capture_output=False)
    if result.stderr:
        print(result.stderr.strip(), flush=True)
    if result.returncode != 0 or not video.exists():
        raise SystemExit(failure_message("Download failed. Update yt-dlp (pip install -U yt-dlp) and try again.",
                                         result, show_error=False))

    audio = job / "source.wav"
    print("\n>>> ffmpeg (extract audio)", flush=True)
    extract = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
        "-vn", "-ac", "1", "-ar", "16000", str(audio),
    ]
    if subprocess.run(extract).returncode != 0 or not audio.exists():
        raise SystemExit("Could not extract the audio from the downloaded video.")


def transcribe_args(job, args):
    result = ["--audio", job / "source.wav"]
    if args.max_seconds is not None:
        result += ["--max-seconds", args.max_seconds]
    return result


def mux_volume_args(args):
    """--original-volume for mux_dub.py; without the option its own default applies."""
    if args.original_volume is None:
        return []
    return ["--original-volume", args.original_volume]


def mux_subs_args(args):
    """Subtitle options for mux_dub.py; without --subs nothing is passed (video stays as is)."""
    if not args.subs:
        return []
    result = ["--subs"]
    if args.sub_font:
        result += ["--sub-font", args.sub_font]
    if args.sub_font_size is not None:
        result += ["--sub-font-size", args.sub_font_size]
    if args.sub_bar is not None:
        result += ["--sub-bar", args.sub_bar]
    return result


def stage_to_redo(args, done, has_timeline):
    """Which stage to rewind to, or None. --redo wins; --subs/--original-volume only redo mux."""
    if args.redo:
        return args.redo
    if args.subs and not has_timeline:
        return "assemble"  # jobs from before subtitles existed have no dub_timeline.json
    if args.subs or args.original_volume is not None:
        return "mux"  # only the last stage depends on them
    return None


def clips_present(job):
    """True when every voice clip listed in the results file is still on disk."""
    rows = read_json_file(job / "block_tts_duration_results_fitted.json")
    if not isinstance(rows, list) or not rows:
        return False
    return all(isinstance(row, dict) and (job / str(row.get("audio_file", ""))).is_file() for row in rows)


def read_json_file(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stage_for_missing_files(job, done):
    """Stage to rewind to when a later stage must run but CLEANUP removed what it reads.

    Only the voice (speech stage) is read again, from the saved translation and shortened
    text; nothing is translated or shortened again. None when nothing is missing.
    """
    if "mux" in done:
        return None
    clips = clips_present(job)
    if "assemble" in done and not (job / "dub_output" / "dub_track.wav").is_file():
        return "assemble" if clips else "speech"
    if "assemble" not in done and "speech" in done and not clips:
        return "speech"
    return None


def make_thumbnail(job, args):
    """The vertical thumbnail of a finished video. A failure here never fails the dub."""
    if args.no_thumbnail or not thumbnail.enabled():
        return
    try:
        thumbnail.make(job)
    except (RuntimeError, OSError) as error:
        print(f"\nNo thumbnail ({error}). Make it later with: python thumbnail.py {Path(job).name}")


def stage_actions(url, job, args):
    return {
        "download": lambda: download(url, job, args.max_height, cookie_arguments(args.yt_cookies_from_browser, args.yt_cookies)),
        "transcribe": lambda: run_script(job, "pipeline.py", *transcribe_args(job, args)),
        "speech": lambda: run_script(job, "speech.py", *(["--fresh"] if args.redo == "speech" else [])),
        "assemble": lambda: run_script(job, "assemble_dub.py"),
        "mux": lambda: run_script(job, "mux_dub.py", "--video", job / "source.mp4",
                                       *mux_volume_args(args), *mux_subs_args(args)),
    }


# ---------------------------------------------------------
# Main flow
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="YouTube link")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="only dub the first N seconds (default: the whole video)")
    parser.add_argument("--max-height", type=int, default=720,
                        help="largest video height to download (default 720)")
    parser.add_argument("--yt-cookies-from-browser", default=None, metavar="BROWSER",
                        help="read the YouTube cookies of this browser (chrome, edge, firefox, brave...) when "
                             "YouTube asks to confirm you are not a bot (default: YT_COOKIES_FROM_BROWSER in .env)")
    parser.add_argument("--yt-cookies", default=None, metavar="FILE",
                        help="cookies.txt for yt-dlp (default: YT_COOKIES_FILE in .env)")
    parser.add_argument("--redo", choices=STAGE_NAMES,
                        help="run this stage again, and every stage after it")
    parser.add_argument("--original-volume", type=float, default=None,
                        help="volume of the original audio under the dub, 0 to 1 (default: mux_dub.py's 0.02, "
                             "0 drops it); changing it on a finished job only redoes the mux stage")
    parser.add_argument("--subs", action="store_true",
                        help="burn Vietnamese subtitles into a black bar added below the video (the original "
                             "Chinese text stays visible); on a finished job only the last stage is redone")
    parser.add_argument("--no-subs", action="store_true",
                        help="make this video without subtitles even if it was last made with them")
    parser.add_argument("--sub-font", default=None,
                        help="font with Vietnamese diacritics (default: SUB_FONT in .env, else Arial)")
    parser.add_argument("--sub-font-size", type=int, default=None,
                        help="subtitle size in pixels of the video (default: automatic, or SUB_FONT_SIZE)")
    parser.add_argument("--sub-bar", type=int, default=None,
                        help="height of the black bar in pixels (default: automatic, or SUB_BAR)")
    parser.add_argument("--cleanup", choices=cleanup.LEVELS, default=None,
                        help="after the video is made: clips = delete the voice clips and audio files, all = also "
                             "the source video and dub track (default: CLEANUP in .env, else none)")
    parser.add_argument("--no-thumbnail", action="store_true",
                        help="do not make the vertical 9:16 thumbnail (dub_output/thumbnail.jpg) after the video "
                             "(THUMBNAIL=0 in .env does the same)")
    parser.add_argument("--speaker", choices=("auto", *video_brief.SPEAKERS), default=None,
                        help="who speaks in the video: male or female helps the translation with forms of "
                             "address and picks TTS_VOICE_MALE / TTS_VOICE_FEMALE from .env if set; auto "
                             "lets the video brief guess (default: keep the earlier choice for this video)")
    parser.add_argument("--glossary-only", action="store_true",
                        help="create the job folder and glossary.json, then stop")
    args = parser.parse_args()
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    if args.max_height <= 0:
        parser.error("--max-height must be positive")
    if args.original_volume is not None and not 0 <= args.original_volume <= 1:
        parser.error("--original-volume must be between 0 and 1")
    for name in ("sub_font_size", "sub_bar"):
        if getattr(args, name) is not None and getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be 0 or more")
    return args


def main():
    run_local_checks()
    args = parse_args()
    preflight()

    cookies = cookie_arguments(args.yt_cookies_from_browser, args.yt_cookies)
    video_id, data = fetch_video(args.url, cookies)
    job = JOBS_DIR / video_id
    job.mkdir(parents=True, exist_ok=True)
    info = save_video_info(job, data, args.speaker)
    print(f"Title: {info['title'] or '(none)'} | speaker: {info['speaker'] or 'auto'}"
          + (f" | voice: {voice_for(info['speaker'])}" if voice_for(info["speaker"]) else ""))
    glossary = job / "glossary.json"
    if not glossary.exists():
        # Empty on purpose: the default list holds terms of one specific video.
        glossary.write_text("[]\n", encoding="utf-8")
    print(f"Video {video_id}\nJob folder: {job}")
    print(f"Glossary (edit before the transcribe stage to pin names): {glossary}")
    if args.glossary_only:
        return

    state = load_state(job, args.max_seconds)
    redo = stage_to_redo(args, state["done"], (job / "dub_output" / "dub_timeline.json").is_file())
    if redo:
        state["done"] = forget_from(state["done"], redo)
    saved_options = state.get("mux_options")
    if saved_options is None and (job / "dub_output" / "dub_subs.ass").is_file():
        saved_options = {"subs": True}  # a video made before options were saved: its subtitle file shows it had them
    state["mux_options"] = apply_mux_options(args, saved_options)  # after stage_to_redo: reuse is no change
    missing = stage_for_missing_files(job, state["done"])
    if missing:
        print(f"Files from an earlier CLEANUP are missing: redoing the {missing} stage "
              "(no translation or shortening is repeated)")
        state["done"] = forget_from(state["done"], missing)
    save_state(job, state)
    if "mux" not in state["done"] and not (job / "source.mp4").is_file() and (job / "transcript_raw.json").is_file():
        print("The source video was removed by CLEANUP: downloading it again")
        download(args.url, job, args.max_height, cookies)

    def finish(name):
        state["done"].append(name)
        save_state(job, state)

    actions = stage_actions(args.url, job, args)
    ran_alongside = set()
    for number, (name, description) in enumerate(STAGES, start=1):
        if name in ran_alongside:
            continue
        label = f"[{number}/{len(STAGES)}] {name}: {description}"
        if name in state["done"]:
            print(f"\n{label} -- already done, skipping")
            continue
        print(f"\n{label}")
        if name == "transcribe":
            # Speech reads blocks while the rest of the video is still being translated.
            print(f"[{number + 1}/{len(STAGES)}] speech: {STAGES[number][1]} -- at the same time")
            run_side_by_side(job, transcribe_args(job, args), lambda: finish("transcribe"))
            changed = blocks_changed_after_speech(job)
            if changed:
                # speech.py keeps the clips and shortened text of every unchanged block.
                print(f"\nThe whole-file review changed {len(changed)} blocks "
                      f"({', '.join(map(str, changed))}); shortening and reading only those again")
                run_script(job, "speech.py")
            finish("speech")
            ran_alongside.add("speech")
            continue
        actions[name]()
        finish(name)

    result = job / "dub_output" / "dubbed.mp4"
    make_thumbnail(job, args)  # before the cleanup: CLEANUP=all removes source.mp4, the best picture source
    copy = sync_copy.export(job)  # it never removes dubbed.mp4 anyway
    if copy:
        print(f"\nCopied to {copy} (EXPORT_DIR)")
    level = args.cleanup or cleanup.read_level(os.getenv("CLEANUP"))
    freed = cleanup.clean_job(job, level)
    if freed:
        print(f"\nCleanup ({level}): freed {cleanup.megabytes(freed)}")
    print("\n================================")
    print(f"Done: {result}")
    print("================================")


if __name__ == "__main__":
    main()
