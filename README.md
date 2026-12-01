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
3. Дважды щёлкните `run_windows.bat`. Параметры отчёта необязательны: ФИО,
   группу и ссылку можно вписать в Word. Из командной строки параметры
   передаются так: `run_windows.bat --gpu-bandwidth <ГБ/с>`.

Для видеокарт архитектур Maxwell, Pascal и Volta (например, GTX 10xx) нужен
CUDA Toolkit 12.x: в версии 13 их поддержка удалена.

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

## Ручная сборка

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/work1/benchmarks/work1_benchmarks
```

Если CMake не определил архитектуру видеокарты, задайте её явно,
например `-DCMAKE_CUDA_ARCHITECTURES=75`.
