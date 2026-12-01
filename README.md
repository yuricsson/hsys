# Гибридные вычислительные системы

## Практическая работа № 5. Параллельная редукция

`work5_core` содержит две реализации суммы вектора типа `float`. В NoBr
дерево редукции использует разделяемую память и барьеры блока. В Br
кёрнел собирает суммы варпов через `__shfl_down_sync` и хранит в
разделяемой памяти только восемь частичных сумм. Обе реализации принимают
`VectorView<float>` по значению и принимают указатель на накопитель GPU.
Перед запуском накопитель нужно обнулить в том же потоке CUDA.

Сборка под GTX 1080 Ti требует CUDA Toolkit 12.9 и архитектуры 61. Для другой
видеокарты укажите её архитектуру или уберите параметр, чтобы CMake определил
её автоматически. Команды для Developer PowerShell for VS.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build --target work5_tests work5_benchmarks
build/work5/work5_tests.exe
build/work5/work5_benchmarks.exe --benchmark_repetitions=7 --benchmark_min_time=0.012s --benchmark_enable_random_interleaving=true --benchmark_out_format=json --benchmark_out=bench.json
```

Для верхней точки нужен непрерывный CUDA-буфер размером 8 ГиБ и запас памяти
для контекста. Google Benchmark сообщает об ошибке выделения для размеров,
которые недоступны на устройстве. В `results/pr05` находятся исходный JSON,
CSV со всеми медианами и протоколы проверок. Скрипт `work5/report.py`
строит PDF с обоими графиками и сохраняет CSV. Для PDF требуется Python
с ReportLab и шрифтами Windows или совместимыми шрифтами, передаваемыми
через `--fonts`.

```powershell
python work5/report.py results/pr05/bench.json work5.pdf
```

## Практическая работа № 4. CUDA WMMA

Оператор `operator*` для `Matrix<__half>` использует WMMA для размеров,
кратных 16, если в сборке есть совместимый код для тензорных ядер. Для
остальных размеров и GPU применяется блочная стратегия из работы № 3,
адаптированная к FP16. Обе стратегии хранят входы и выход в FP16 и
накапливают сумму в FP32.

В терминале с C++20-компилятором, CMake, Ninja и CUDA Toolkit выполните:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target work4_tests work4_benchmarks
build/work4/work4_tests --gtest_output=xml:tests.xml
build/work4/work4_benchmarks --benchmark_repetitions=7 --benchmark_min_time=0.025s --benchmark_enable_random_interleaving=true --benchmark_report_aggregates_only=true --benchmark_out_format=json --benchmark_out=bench.json
python work4/plot.py --benchmark bench.json --label "Название GPU" results/experiment
```

На Windows запускайте `build/work4/work4_tests.exe` и
`build/work4/work4_benchmarks.exe`, например из Developer PowerShell for VS.
Для графиков требуется Pillow. По умолчанию CMake собирает код под установленную
видеокарту. При переносе двоичных файлов задайте целевую архитектуру, например,
`-DCMAKE_CUDA_ARCHITECTURES=89` для RTX 4060. Для Pascal используйте CUDA 12.9
и архитектуру 61. Для замера WMMA требуются тензорные ядра и совместимая сборка.

В `results/pr04/bench.json` сохранён эксперимент на GTX 1080 Ti,
в `tests.xml` сохранён протокол Google Test. Файл `sample-rtx4060.csv`
воспроизводит времена из таблицы 1 отчёта О. Э. Власовой. Это отдельный набор
измерений другой реализации. Собственный speedup рассчитывается при наличии
обеих серий в одном запуске.

## Практическая работа № 3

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
