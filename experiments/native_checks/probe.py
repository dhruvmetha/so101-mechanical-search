"""Check ordinary and aligned C++ new in a GNU ld instrumented robot library."""
import ctypes as ct


class Allocations:
    def __init__(self, library):
        self._read = library.read_allocations
        self._read.argtypes = [ct.POINTER(ct.c_size_t)]
        self._read.restype = None
        exercise = library.exercise_allocation_probe
        exercise.argtypes = []
        exercise.restype = None
        self.consume()
        exercise()
        if self.consume() != (1, 8):
            raise RuntimeError("The native allocation probe failed its positive control")

    def consume(self):
        result = (ct.c_size_t * 2)()
        self._read(result)
        return tuple(result)
