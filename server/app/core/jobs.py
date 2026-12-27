from __future__ import annotations

import asyncio


class JobRegistry:
    def __init__(self):
        self._tasks: dict[str, asyncio.Task] = {}

    def track_current(self, job_id: str) -> None:
        task = asyncio.current_task()
        if task:
            self._tasks[job_id] = task

    @property
    def active_count(self) -> int:
        return sum(1 for task in self._tasks.values() if not task.done())

    def finish(self, job_id: str) -> None:
        self._tasks.pop(job_id, None)

    def cancel(self, job_id: str) -> bool:
        task = self._tasks.get(job_id)
        if not task:
            return False
        task.cancel()
        return True

    async def cancel_all(self, timeout: float) -> int:
        """Cancel every job and wait for them; a GPU step ends before its job does."""
        tasks = {task for task in self._tasks.values() if not task.done()} - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)
        return len(tasks)
