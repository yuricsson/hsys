# Гибридные вычислительные системы

Практическая работа № 2: наивное умножение матриц на CUDA (паттерн data + view).

## Структура

    work1/core        Data<AtomT>: RAII-владелец памяти устройства
    work2/core        MatrixView, Matrix, kernel_matmul_naive, operator*
    work2/tests       Google Test, эталон - Eigen
    work2/benchmarks  Google Benchmark: CUDA Events и Eigen
    work2/report      построение графиков из результатов измерений
    results           исходные результаты эксперимента и графики

## Требования

- видеокарта NVIDIA, CUDA Toolkit 12.0 или новее;
- CMake 3.24 или новее, Ninja, компилятор с C++20;
- интернет при первой конфигурации (загружаются Eigen, GoogleTest, Benchmark);
- Python 3.10 или новее.

В Windows команды выполняются в "x64 Native Tools Command Prompt for VS".

## Сборка, тесты, измерения

Все команды выполняются из корня проекта. В Windows в путях к программам используйте
обратную косую черту: `build\work2\tests\work2_tests.exe`.

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    build/work2/tests/work2_tests --gtest_output=xml:build/tests.xml
    build/work2/benchmarks/work2_benchmarks --benchmark_repetitions=5 --benchmark_min_time=0.15s --benchmark_out=build/bench.json --benchmark_out_format=json

Перед измерениями закройте программы, нагружающие CPU и GPU.

Проверка утечек памяти устройства:

    compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 build/work2/tests/work2_tests

## Результаты и графики

В `results/` сохранены XML тестов, JSON измерений, журнал Compute Sanitizer и графики эксперимента на NVIDIA GeForce GTX 1080 Ti и Intel Core i7-4720HQ. Для восстановления графиков после нового запуска:

    pip install plotly==5.24.1 kaleido==0.2.1
    python work2/report/plot_pr02.py build/bench.json build/figures

Если CPU не поддерживает AVX2, добавьте при конфигурации `-DHSYS_NATIVE_ARCH=OFF`.

Архив содержит исходные файлы и автономную копию репозитория Git. После
распаковки для восстановления истории выполните `git clone hsys-pr02.bundle`
из каталога с файлом bundle.
