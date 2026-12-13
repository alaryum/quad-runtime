"""Wake the receipt reader on writes and atomic renames below the mounted agent directory."""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from typing import Callable
from threading import Event


def watch_agent_files(directory: Callable, stop: Event, wake: Callable[[], None],
                      status: Callable[[str], None]) -> None:
    if os.name != "nt":
        status("polling")
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    start = kernel.FindFirstChangeNotificationW
    start.argtypes = [wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD]
    start.restype = wintypes.HANDLE
    advance = kernel.FindNextChangeNotification
    advance.argtypes = [wintypes.HANDLE]
    advance.restype = wintypes.BOOL
    close = kernel.FindCloseChangeNotification
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    wait = kernel.WaitForSingleObject
    wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    wait.restype = wintypes.DWORD
    while not stop.is_set():
        try:
            path = directory()
            # FILE_NAME, DIR_NAME, SIZE, LAST_WRITE. Some sync clients replace the entire file.
            handle = start(str(path), True, 1 | 2 | 8 | 16)
        except (OSError, ValueError):
            handle = None
        if not handle or handle == ctypes.c_void_p(-1).value:
            status("polling")
            stop.wait(2)
            continue
        try:
            status("windows_notifications")
            wake()
            while not stop.is_set():
                result = wait(handle, 250)
                if result == 258:  # WAIT_TIMEOUT
                    continue
                if result != 0 or not advance(handle):
                    break
                wake()
        finally:
            close(handle)
            status("polling")
        stop.wait(0.25)
