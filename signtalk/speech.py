"""Speech output: turn text into spoken audio on the Mac.

This is the last stage of the pipeline. It takes a plain string and speaks it
through the Mac's speakers using the built-in macOS `say` command. There is
no text-to-speech library, no API key and no network, so it works offline.

It only works on macOS. On any other system speak() raises a clear error.

Try it from the repository root:

    .venv/bin/python -m signtalk.speech "Hello from SignTalk"
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

SAY_COMMAND = "say"


def _say_path() -> str:
    """Return the path to `say`, or raise if this machine does not have it."""
    if sys.platform != "darwin":
        raise RuntimeError(
            f"Speech uses the macOS 'say' command, which is not available on {sys.platform}."
        )
    path = shutil.which(SAY_COMMAND)
    if path is None:
        raise RuntimeError("The macOS 'say' command was not found on this Mac.")
    return path


def _build_command(voice: str | None, rate_wpm: int | None, output_file: str | None) -> list[str]:
    cmd = [_say_path()]
    if voice:
        cmd += ["-v", voice]
    if rate_wpm:
        cmd += ["-r", str(int(rate_wpm))]
    if output_file:
        cmd += ["-o", output_file]
    return cmd


def speak(
    text: str,
    voice: str | None = None,
    rate_wpm: int | None = None,
    wait: bool = True,
    output_file: str | None = None,
) -> subprocess.Popen[bytes] | None:
    """Speak `text` aloud.

    Args:
        text: What to say. Empty or blank text is ignored.
        voice: A macOS voice name such as "Samantha". None uses the system
            default. Run `say -v '?'` in Terminal to list voices.
        rate_wpm: Speaking rate in words per minute. None uses the default.
        wait: If True, return only after speaking finishes. If False, start
            speaking and return at once, so a live demo loop keeps running.
            The running process is returned so the caller can wait on it.
        output_file: If given, write the audio to this file (for example
            "hello.aiff") instead of playing it. Used to check speech works
            without listening.

    Returns:
        None when wait is True or text is blank. The running process when
        wait is False.
    """
    if not text or not text.strip():
        return None

    cmd = _build_command(voice, rate_wpm, output_file)
    # The text goes in on standard input rather than as an argument, so text
    # that starts with "-" cannot be mistaken for an option.
    data = text.encode("utf-8")

    if wait:
        subprocess.run(cmd, input=data, check=True)
        return None

    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert process.stdin is not None
    process.stdin.write(data)
    process.stdin.close()
    return process


def main() -> None:
    parser = argparse.ArgumentParser(description="Speak a string using the macOS say command.")
    parser.add_argument("text", nargs="?", default="Hello. This is SignTalk.", help="text to speak")
    parser.add_argument("--voice", default=None, help="macOS voice name, for example Samantha")
    parser.add_argument("--rate", type=int, default=None, help="words per minute")
    parser.add_argument("--output", default=None, help="write audio to this file instead of playing it")
    args = parser.parse_args()

    speak(args.text, voice=args.voice, rate_wpm=args.rate, output_file=args.output)
    where = f"to {args.output}" if args.output else "aloud"
    print(f"Spoke {where}: {args.text!r}")


if __name__ == "__main__":
    main()
