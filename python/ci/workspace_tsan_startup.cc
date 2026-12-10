// SPDX-License-Identifier: BSD-3-Clause

#include <iostream>
#include <thread>

int main() {
  int value = 0;
  std::thread worker([&] { value = 1; });
  worker.join();
  if (value != 1) {
    return 1;
  }
  std::cout << "TSAN_THREAD_JOIN_OK\n";
}
