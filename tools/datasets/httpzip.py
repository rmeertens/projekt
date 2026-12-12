import urllib.request, io, zipfile
class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (for zipfile)."""
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD'))
        self.size = int(r.headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def _blk(self, i):
        if i not in self.cache:
            a, b = i * self.block, min(self.size, (i + 1) * self.block) - 1
            self.cache[i] = urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={a}-{b}'})).read()
            if len(self.cache) > 64: self.cache.pop(next(iter(self.cache)))
        return self.cache[i]
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        out = bytearray()
        while len(out) < n:
            i, o = divmod(self.pos + len(out), self.block)
            out += self._blk(i)[o:o + n - len(out)]
        b[:n] = out; self.pos += n
        return n
def open_zip(url): return zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 16))
