"""남은 시간을 확인해 후보 생성을 중단한다. 운영체제를 통한 강제 종료는 아니다."""

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Deadline:
    """end는 time.monotonic() 기준의 종료 시각이다. 무한대이면 시간 제한을 두지 않는다."""

    end: float = math.inf

    def check(self) -> None:
        if time.monotonic() >= self.end:
            raise TimeoutError("construction deadline reached")

    def remaining(self) -> float:
        return max(0.0, self.end - time.monotonic())
