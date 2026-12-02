"""A TCP port that hands the same bytes to every client: the SBS-1 feed (sbs.py,
port 30003 by custom) and the Beast feed (beast.py, port 30005).

Data only ever goes out; nothing a client sends is read. Clients are accepted on
a thread of their own and sent to without blocking, so a client that can't keep
up, or has gone, is dropped at the next send rather than allowed to hold up
decoding.
"""

import socket
import threading


class Broadcaster:
    def __init__(self, host: str, port: int) -> None:
        self._listener = socket.create_server((host, port))
        self.address: tuple[str, int] = self._listener.getsockname()[:2]
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return  # the listener was closed
            client.setblocking(False)
            with self._lock:
                self._clients.append(client)

    def send(self, data: bytes) -> None:
        with self._lock:
            for client in list(self._clients):
                try:
                    client.sendall(data)
                except OSError:  # gone, or its buffer is full: it is too slow
                    self._clients.remove(client)
                    client.close()

    def close(self) -> None:
        self._listener.close()
        with self._lock:
            for client in self._clients:
                client.close()
            self._clients.clear()
