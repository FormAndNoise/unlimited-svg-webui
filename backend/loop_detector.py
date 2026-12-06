from __future__ import annotations


class LoopDetector:
    """
    Lightweight tail-repetition detector for SVG token streams.

    Flags degenerate LLM loops such as:
      - A 20..300-char block repeated >= 4 consecutive times at the tail
      - A 4..19-char non-whitespace motif repeated >= 12 consecutive times at the tail
      - A single non-whitespace character repeated >= 64 consecutive times at the tail
    """

    def __init__(self, window_chars: int = 2048, check_stride_chars: int = 48) -> None:
        self._window_chars = window_chars
        self._check_stride_chars = check_stride_chars
        self._tail = ""
        self._since_check = 0
        self._loop_suspected = False

    @property
    def loop_suspected(self) -> bool:
        return self._loop_suspected

    def feed(self, text: str) -> bool:
        if not text:
            return self._loop_suspected
        self._tail = (self._tail + text)[-self._window_chars:]
        self._since_check += len(text)
        if self._since_check >= self._check_stride_chars or len(text) >= 24:
            self._since_check = 0
            if self._detect_tail_loop(self._tail):
                self._loop_suspected = True
        return self._loop_suspected

    @staticmethod
    def _detect_tail_loop(tail: str) -> bool:
        n = len(tail)
        if n < 64:
            return False

        # Trim trailing whitespace so loop right before newline/space is still caught
        s = tail.rstrip()
        m = len(s)
        if m < 64:
            return False

        # 1. Single character spam (e.g. "0000000..." or "........")
        last_ch = s[-1]
        if not last_ch.isspace() and s.endswith(last_ch * 64):
            return True

        # 2. Short non-whitespace motif (4..19 chars) repeated >= 12 times consecutively
        max_short = min(19, m // 12)
        for p in range(4, max_short + 1):
            unit = s[m - p : m]
            if not unit.strip():
                continue
            if s.endswith(unit * 12):
                return True

        # 3. Medium/long SVG element or coordinate block (20..300 chars) repeated >= 4 times consecutively
        max_long = min(300, m // 4)
        for p in range(20, max_long + 1):
            unit = s[m - p : m]
            if not unit.strip():
                continue
            if s.endswith(unit * 4):
                return True

        return False
