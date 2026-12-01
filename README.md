# Гибридные вычислительные системы

Практическая работа № 3. Блочное умножение матриц на CUDA с разделяемой памятью.

- `work3/core` содержит блочный кёрнел и новую реализацию `operator*`.
- `work3/tests` запускает проверки Google Test из второй работы с новой реализацией
  оператора и проверяет обе стратегии на матрицах с неполными тайлами.
- `work3/benchmarks` измеряет прежний и новый кёрнелы с помощью CUDA Events.
- `results/pr03` содержит результаты измерений и проверки, таблицу и графики.

## Сборка и повторение эксперимента

Требуются CUDA Toolkit с поддержкой C++20 и архитектуры видеокарты, CMake 3.24+,
Ninja и совместимый компилятор C++20. При первой сборке CMake загружает Eigen,
Google Test и Google Benchmark. На Windows используйте x64 Native Tools Command Prompt.
Ниже приведены команды для Windows.

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
build\work3\tests\work3_tests.exe --gtest_output=xml:build/tests.xml
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 build\work3\tests\work3_tests.exe
build\work3\benchmarks\work3_benchmarks.exe --benchmark_repetitions=7 --benchmark_min_time=0.06s --benchmark_enable_random_interleaving=true --benchmark_out=build/bench.json --benchmark_out_format=json
py -m pip install Pillow
py work3/report/plot_pr03.py build/bench.json build/figures
```

Сборка проверена на GeForce GTX 1080 Ti (sm_61) с CUDA Toolkit 12.9 и MSVC 19.44.
Для этой карты при выборе Toolkit учитывайте поддержку компиляции под sm_61.

`work2_core` сохраняет прежний `operator*`, а `work3_core` предоставляет новую
версию с той же сигнатурой. Цели для двух работ связываются с соответствующей
библиотекой. Наивный запуск переиспользуется через `work2_naive`.

Архив содержит исходные файлы и автономную копию репозитория Git. Из
корня распакованного архива можно выполнить `git clone hsys-pr03.bundle`.
