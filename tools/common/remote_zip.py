"""HTTP の Range 要求で、リモートの ZIP から必要なメンバーだけを読む。"""
import io
import urllib.request


class HttpRangeReader(io.RawIOBase):
    """リモートファイルをシーク可能なストリームとして扱う（zipfile.ZipFile にそのまま渡せる）。

    url と、ファイルの総バイト数 size を与える。読んだバイト数は transferred に入る。
    """

    def __init__(self, url, size, timeout=120):
        self.url, self.size, self.timeout = url, size, timeout
        self.position = 0
        self.transferred = 0

    def seekable(self): return True

    def readable(self): return True

    def tell(self): return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size <= 0:
            return b''
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={self.position}-{self.position + size - 1}'})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise RuntimeError(f'HTTP Range unsupported: {response.status}; stopped before reading full ZIP')
            raw = response.read()
        if len(raw) != size:
            raise IOError('Incomplete HTTP range')
        self.position += len(raw)
        self.transferred += len(raw)
        return raw
