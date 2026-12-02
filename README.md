# hsys — гибридные вычислительные системы

## Практическая работа №1: CUDA, паттерн data + view

| Компонент | Назначение |
|---|---|
| `Data<T>` | RAII-владелец массива в памяти устройства |
| `VectorView<T>` | тривиально копируемое представление для кёрнелов |
| `Vector<T>` | фасад: `shared_ptr<Data<T>>` и `VectorView<T>` |
| `add`, `operator+` | сложение векторов кёрнелом `kernel_vecadd` |

```
work1/
  core/        библиотека work1_core
  tests/       Google Test, эталон — Eigen
  benchmarks/  Google Benchmark, CUDA Events API
  scripts/     графики и отчёт
run.py         сборка, тесты, замеры, отчёт
```

## Практическая работа №2: наивное умножение матриц

| Компонент | Назначение |
|---|---|
| `MatrixView<T>` | тривиально копируемое представление матрицы (row-major) |
| `Matrix<T>` | фасад: `shared_ptr<Data<T>>` и `MatrixView<T>` |
| `matmul_naive`, `operator*` | кёрнел `kernel_matmul_naive`, двумерная сетка |

```
work2/
  core/        библиотека work2_core (использует Data из work1_core)
  tests/       Google Test, эталон — Eigen
  benchmarks/  Google Benchmark, CUDA Events API
  scripts/     графики и отчёт
```

Сборка, тесты, проверка утечек, замеры и отчёт одной командой:

```bash
pip install -r work1/scripts/requirements.txt
python run.py --work 2
```

В Windows: `run_windows.bat --work 2`. Результаты появятся в
`results/work2/`.

## Практические работы № 3–5

| Работа | Реализация | Результаты |
|---|---|---|
| № 3 | [Блочное умножение матриц с разделяемой памятью](work3) | [Замеры, графики и тесты](results/pr03) |
| № 4 | [Умножение матриц FP16 с CUDA WMMA](work4) | [Замеры, графики и тесты](results/pr04) |
| № 5 | [Редукция вектора с разделяемой памятью и обменом регистрами внутри варпа](work5) | [Замеры и тесты](results/pr05) |

Команды сборки и запуска тестов для всех пяти работ.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Для работ № 3–5 бенчмарки находятся в `build/work3/benchmarks`,
`build/work4` и `build/work5` соответственно. Дополните имя программы
суффиксом `.exe` в Windows. В работе № 4 кёрнел WMMA требует видеокарту
с Tensor Cores. На Pascal работает вариант с разделяемой памятью.
Для верхней точки бенчмарка работы № 5 нужен буфер видеопамяти на 8 ГиБ.
Скрипт `work5/report.py` строит PDF с графиками из JSON Google Benchmark.

## Требования

- видеокарта NVIDIA с драйвером;
- CUDA Toolkit 12.0 или новее;
- CMake 3.24 или новее, Ninja, компилятор с поддержкой C++20;
- Python 3.9 или новее;
- интернет при первой сборке (Eigen, Google Test, Google Benchmark).

## Запуск всего одной командой

```bash
pip install -r work1/scripts/requirements.txt
python run.py --student "И.О. Фамилия" --group "ЗКИ22-07Б" \
  --repo "https://github.com/<логин>/hsys" --gpu-bandwidth <ГБ/с>
```

`--gpu-bandwidth` — паспортная пропускная способность памяти вашей
видеокарты из спецификации производителя (необязательный параметр).
Результаты появятся в `results/`: `report.docx`, графики, `tests.xml`,
`benchmarks.json`, `leaks.log`.

На время замеров закройте программы, нагружающие CPU и GPU.

### Windows: запуск одним файлом

1. Установите по порядку:
   - драйвер NVIDIA;
   - Visual Studio 2022 или новее (или Build Tools) с рабочей нагрузкой
     «Разработка классических приложений на C++»;
   - CUDA Toolkit;
   - Python 3.
2. Распакуйте проект в папку без пробелов и русских букв, например `C:\hsys`.
3. Дважды щёлкните `run_windows.bat` (если в системе нет CMake или
   Ninja, файл установит их сам). Параметры отчёта необязательны: ФИО,
   группу и ссылку можно вписать в Word. Из командной строки параметры
   передаются так: `run_windows.bat --gpu-bandwidth <ГБ/с>`.

Для видеокарт архитектур Maxwell, Pascal и Volta (например, GTX 10xx) нужен
CUDA Toolkit 12.9: в версии 13 их поддержка удалена. `run_windows.bat`
использует CUDA 12.9, если она установлена. Дополнительно нужен компонент
Visual Studio «MSVC v143 - VS 2022 C++ x64/x86 build tools (v14.44)».

Вывод команд сохраняется в `results/log.txt`.

### Google Colab (если нет своей видеокарты NVIDIA)

1. «Среда выполнения» → «Сменить среду выполнения» → GPU.
2. Загрузите `hsys.zip` на панели файлов и выполните в ячейке:

```bash
!unzip -q -o hsys.zip
!apt-get -qq install -y ninja-build
%cd hsys
!pip install -q -r work1/scripts/requirements.txt
!python run.py --student "И.О. Фамилия" --group "ЗКИ22-07Б"
```

3. Скачайте `results/report.docx`.

Процессор в Colab виртуальный и разделяемый, поэтому разброс замеров CPU
может быть больше, чем на личном компьютере.

## Результаты

Intel Core i7-4720HQ, NVIDIA GeForce GTX 1080 Ti, Windows 10, CUDA 12.9;
сложение векторов `float`, медиана по 5 повторениям.

| n | CUDA, мкс | Eigen, мкс | Ускорение |
|---:|---:|---:|---:|
| 4 096 | 5,63 | 0,837 | 0,15 |
| 32 768 | 6,27 | 10,2 | 1,63 |
| 2 097 152 | 67,3 | 1 928 | 28,6 |
| 16 777 216 | 519 | 15 516 | 29,9 |

Все 34 теста пройдены, `compute-sanitizer` утечек не обнаружил.

Паспортные характеристики оборудования для отчёта заданы в
`work1/scripts/hardware.json` и подключаются параметром
`make_report.py --hardware`. Для другого компьютера замените значения.

## Ручная сборка

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/work1/benchmarks/work1_benchmarks
```

Если CMake не определил архитектуру видеокарты, задайте её явно,
например `-DCMAKE_CUDA_ARCHITECTURES=75`.
