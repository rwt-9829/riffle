// Cache-line aligned storage for the solver's SIMD hand arrays.
#pragma once
#include <cstddef>
#include <limits>
#include <new>
#include <type_traits>

namespace nlhe {

template <class T>
struct AlignedAllocator {
  using value_type = T;
  using is_always_equal = std::true_type;
  static constexpr std::size_t alignment = alignof(T) > 64 ? alignof(T) : 64;
  AlignedAllocator() = default;
  template <class U> AlignedAllocator(const AlignedAllocator<U>&) noexcept {}
  T* allocate(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
    return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{alignment}));
  }
  void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t{alignment}); }
  template <class U> bool operator==(const AlignedAllocator<U>&) const noexcept { return true; }
  template <class U> bool operator!=(const AlignedAllocator<U>&) const noexcept { return false; }
};

}  // namespace nlhe
