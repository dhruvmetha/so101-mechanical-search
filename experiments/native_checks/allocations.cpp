// GNU ld --wrap counts calls from the linked translation units only.
#include <cstddef>
#include <new>

namespace {
thread_local std::size_t calls = 0, bytes = 0;
void request(std::size_t size) {
    ++calls;
    bytes += size;
}
} // namespace

extern "C" {
void *__real__Znwm(std::size_t);
void *__real__Znam(std::size_t);
void *__real__ZnwmSt11align_val_t(std::size_t, std::align_val_t);
void *__real__ZnamSt11align_val_t(std::size_t, std::align_val_t);
void *__wrap__Znwm(std::size_t size) {
    request(size);
    return __real__Znwm(size);
}
void *__wrap__Znam(std::size_t size) {
    request(size);
    return __real__Znam(size);
}
void *__wrap__ZnwmSt11align_val_t(std::size_t size, std::align_val_t alignment) {
    request(size);
    return __real__ZnwmSt11align_val_t(size, alignment);
}
void *__wrap__ZnamSt11align_val_t(std::size_t size, std::align_val_t alignment) {
    request(size);
    return __real__ZnamSt11align_val_t(size, alignment);
}
void read_allocations(std::size_t *out) {
    out[0] = calls;
    out[1] = bytes;
    calls = bytes = 0;
}
}

// Test-only positive control. The direct call is intercepted by GNU ld.
extern "C" void exercise_allocation_probe() {
    ::operator delete(::operator new(8));
}
