#!/usr/bin/env python3
"""Формирует графики и отчёт по практической работе № 2 из результатов измерений.

Пример:
    python work2/scripts/make_report.py --bench benchmarks.json \\
        --tests tests.xml --system system.json -o report.docx

Проще всего запустить всё сразу: python run.py --work 2.

Без --bench и --tests создаётся черновик: места для результатов выделены жёлтым.
Числа в отчёт попадают только из переданных файлов.
"""

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

ROOT = Path(__file__).resolve().parents[2]
HARDWARE = ROOT / "work1/scripts/hardware.json"
REPOSITORY = "https://github.com/yuricsson/hsys"
SIZES = [16, 32, 64, 128, 256, 512, 1024]
UNIT_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
CPU_NAME, GPU_NAME = "Eigen (CPU, float)", "CUDA (GPU, naive, float)"


# ---------------------------------------------------------------- данные

def load_bench(path):
    """Возвращает (context, {имя: {n: время_мс}}, {имя: (коэф., RMS)})."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    samples, fits = {}, {}
    for entry in raw["benchmarks"]:
        if entry.get("error_occurred"):
            sys.exit(f"Бенчмарк {entry['name']} завершился с ошибкой: {entry.get('error_message')}")
        parts = entry.get("run_name", entry["name"]).split("/")
        name = parts[0].split("_BigO")[0].split("_RMS")[0]
        if entry.get("run_type") == "aggregate":
            if entry.get("aggregate_name") == "BigO":
                fits.setdefault(name, {})["coef"] = entry["real_coefficient"] * UNIT_MS[entry.get("time_unit", "ns")]
            elif entry.get("aggregate_name") == "RMS":
                fits.setdefault(name, {})["rms"] = entry["rms"]
            continue
        time_ms = entry["real_time"] * UNIT_MS[entry["time_unit"]]
        samples.setdefault(name, {}).setdefault(int(parts[1]), []).append(time_ms)
    times = {k: {n: statistics.median(v) for n, v in s.items()} for k, s in samples.items()}
    for name in ("matmul_cuda", "matmul_eigen"):
        missing = [n for n in SIZES if n not in times.get(name, {})]
        if missing:
            sys.exit(f"В {path} нет результатов {name} для N = {missing}")
    repetitions = min(len(v) for s in samples.values() for v in s.values())
    # Наибольший разброс между повторами: (макс - мин) / медиана.
    spread = max(((max(v) - min(v)) / times[k][n], k, n)
                 for k, s in samples.items() for n, v in s.items())
    return raw["context"], times, fits, repetitions, spread


def load_tests(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    failed = sum(1 for c in cases if c.find("failure") is not None or c.find("error") is not None)
    skipped = sum(1 for c in cases if c.find("skipped") is not None or c.get("status") == "notrun")
    sized = sum(1 for c in cases if "MatmulTest" in c.get("classname", ""))
    return {"total": len(cases), "failed": failed, "skipped": skipped, "sized": sized}


def command_output(*command):
    if shutil.which(command[0]) is None:
        return ""
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


# ---------------------------------------------------------------- графики

def plot(path, title, y_title, series):
    """Строит график в двойном логарифмическом масштабе (plotly, иначе matplotlib)."""
    try:
        import plotly.graph_objects as go

        figure = go.Figure()
        for label, values in series:
            figure.add_trace(go.Scatter(x=SIZES, y=values, mode="lines+markers", name=label))
        figure.update_layout(
            title=title, template="plotly_white", width=1000, height=600, font={"size": 18},
            showlegend=len(series) > 1, legend={"orientation": "h", "y": -0.2})
        figure.update_xaxes(title="N", type="log", tickvals=SIZES)
        figure.update_yaxes(title=y_title, type="log", dtick=1)
        figure.write_html(path.with_suffix(".html"))
        figure.write_image(path, scale=2)  # требуется пакет kaleido
        return
    except Exception as error:  # noqa: BLE001 - любой сбой plotly/kaleido
        print(f"plotly не смог сохранить {path.name} ({error}); используется matplotlib")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(10, 6), dpi=200)
    for label, values in series:
        axes.plot(SIZES, values, marker="o", label=label)
    axes.set(title=title, xlabel="N", ylabel=y_title, xscale="log", yscale="log")
    axes.set_xticks(SIZES, [str(n) for n in SIZES])
    axes.minorticks_off()
    axes.grid(True, alpha=0.3)
    if len(series) > 1:
        axes.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


# ---------------------------------------------------------------- оформление

class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Mm(210), Mm(297)
        section.left_margin, section.right_margin = Mm(30), Mm(15)
        section.top_margin, section.bottom_margin = Mm(20), Mm(20)
        section.footer_distance = Mm(10)
        section.different_first_page_header_footer = True

        for name in ("Normal", "Heading 1"):
            style = self.doc.styles[name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(14)
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            for attribute in list(fonts.attrib):
                del fonts.attrib[attribute]
            for key in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(key), "Times New Roman")
        normal = self.doc.styles["Normal"].paragraph_format
        normal.space_before = normal.space_after = Pt(0)
        normal.line_spacing = 1.5
        heading = self.doc.styles["Heading 1"]
        heading.font.bold = True
        heading.font.color.rgb = None
        color = heading.element.rPr.find(qn("w:color"))
        if color is not None:
            heading.element.rPr.remove(color)
        fmt = heading.paragraph_format
        fmt.first_line_indent = Mm(12.5)
        fmt.space_before, fmt.space_after = Pt(12), Pt(12)
        fmt.keep_with_next = True

        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)

    def para(self, *parts, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, spacing=None,
             size=None, bold=False, keep=False):
        """Абзац. Часть вида ("todo", текст) выделяется жёлтым."""
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = align
        fmt = paragraph.paragraph_format
        if indent:
            fmt.first_line_indent = Mm(12.5)
        if spacing:
            fmt.line_spacing = spacing
        fmt.keep_with_next = keep
        for part in parts:
            todo = isinstance(part, tuple)
            run = paragraph.add_run(part[1] if todo else part)
            run.bold = bold
            if size:
                run.font.size = Pt(size)
            if todo:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return paragraph

    def heading(self, text):
        self.doc.add_heading(text, level=1)

    def listing(self, number, caption, code):
        self.para(f"Листинг {number} – {caption}", align=WD_ALIGN_PARAGRAPH.LEFT,
                  indent=False, keep=True)
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(8)
        run = paragraph.add_run(code.rstrip())
        run.font.name = "Courier New"
        run.font.size = Pt(9)

    def table(self, number, caption, header, rows):
        self.para(f"Таблица {number} – {caption}", align=WD_ALIGN_PARAGRAPH.LEFT,
                  indent=False, spacing=1.0, keep=True)
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for index, row in enumerate([header, *rows]):
            cells = table.rows[0].cells if index == 0 else table.add_row().cells
            for cell, value in zip(cells, row):
                paragraph = cell.paragraphs[0]
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.line_spacing = 1.0
                paragraph.paragraph_format.keep_with_next = index < len(rows)
                run = paragraph.add_run(value)
                run.font.size = Pt(12)
                run.bold = index == 0
                if value == "…":
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    def figure(self, number, caption, path):
        if path is None:
            self.para(("todo", f"[Здесь будет рисунок {number}: нужны результаты измерений]"),
                      align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, keep=True)
        else:
            self.doc.add_picture(str(path), width=Mm(160))
            picture = self.doc.paragraphs[-1]
            picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
            picture.paragraph_format.keep_with_next = True
            picture.paragraph_format.space_before = Pt(12)
        self.para(f"Рисунок {number} – {caption}", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False)


def title_page(report, args):
    def center(text, **kwargs):
        report.para(text, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, spacing=1.0, **kwargs)

    def gap(lines):
        for _ in range(lines):
            center("")

    for line in ("Министерство науки и высшего образования РФ",
                 "Федеральное государственное автономное",
                 "образовательное учреждение высшего образования"):
        center(line)
    center("«СИБИРСКИЙ ФЕДЕРАЛЬНЫЙ УНИВЕРСИТЕТ»", bold=True)
    gap(1)
    center("Институт космических и информационных технологий")
    center("Кафедра «Высокопроизводительные вычисления»")
    gap(4)
    center("ОТЧЁТ ПО ПРАКТИЧЕСКОЙ РАБОТЕ № 2", bold=True, size=16)
    gap(1)
    center("по дисциплине «Гибридные вычислительные системы»")
    gap(1)
    center("«Работа с двумерными сетками нитей. Наивное умножение матриц»")
    gap(5)

    table = report.doc.add_table(rows=2, cols=3)
    people = [
        (["Преподаватель"], ["С.А. Тарасов"]),
        (["Студент ", args.group or "__________"], [args.student or "______________"]),
    ]
    for row, (left, right) in zip(table.rows, people):
        contents = (left, ["_______________"], right)
        captions = ("номер группы" if left[0].startswith("Студент") else "", "подпись, дата", "")
        for cell, parts, caption, width in zip(row.cells, contents, captions, (65, 55, 45)):
            cell.width = Mm(width)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.line_spacing = 1.0
            for part in parts:
                todo = isinstance(part, tuple)
                run = paragraph.add_run(part[1] if todo else part)
                if todo:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            small = cell.add_paragraph()
            small.paragraph_format.line_spacing = 1.0
            small.paragraph_format.space_after = Pt(14)
            small.add_run(caption).font.size = Pt(10)
    gap(7)
    center("Красноярск 2026")
    report.doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)


def source(relative_path, tag):
    """Фрагмент между строками // [listing:tag] и // [/listing]."""
    text = (ROOT / relative_path).read_text(encoding="utf-8")
    begin = text.index(f"// [listing:{tag}]\n")
    begin = text.index("\n", begin) + 1
    return text[begin: text.index("// [/listing]", begin)]


# ---------------------------------------------------------------- анализ

def ru(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def sig(value):
    """Три значащие цифры без экспоненциальной записи."""
    if value == 0:
        return "0"
    return ru(value, max(0, 2 - math.floor(math.log10(abs(value)))))


def exponent(times, sizes):
    """Показатель p в t ~ N^p: наклон МНК-прямой в логарифмических координатах."""
    xs = [math.log(n) for n in sizes]
    ys = [math.log(times[n]) for n in sizes]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    return (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
            / sum((x - mean_x) ** 2 for x in xs))


def ratios_text(times):
    return "; ".join(f"{a}→{b}: {ru(times[b] / times[a], 2)}" for a, b in zip(SIZES, SIZES[1:]))


def scientific(value):
    """Число вида 4,43·10⁻⁸."""
    power = math.floor(math.log10(abs(value)))
    digits = str(power).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{ru(value / 10 ** power, 2)}·10{digits}"


def complexity_text(device, times):
    large = SIZES[-4:]
    p = exponent(times, large)
    if p < 2.75:
        verdict = ("что заметно меньше 3: асимптотический режим ещё не достигнут либо с ростом N "
                   "загрузка вычислителя продолжает повышаться")
    elif p <= 3.25:
        verdict = "что согласуется с теоретической оценкой O(N³)"
    else:
        verdict = ("что заметно больше 3: с ростом N падает эффективность работы с памятью "
                   "(вероятная причина – данные перестают помещаться в кэш)")
    return (f"{device}: отношения времён при удвоении N (теория – 8): {ratios_text(times)}. "
            f"Показатель степени, оценённый по N от {large[0]} до {large[-1]}, равен {ru(p, 2)}, "
            f"{verdict}.")


def analysis(report, times, fits):
    gpu, cpu = times["matmul_cuda"], times["matmul_eigen"]
    speedup = {n: cpu[n] / gpu[n] for n in SIZES}
    flops = {name: {n: 2 * n ** 3 / (t[n] * 1e-3) / 1e9 for n in SIZES}
             for name, t in (("gpu", gpu), ("cpu", cpu))}

    report.para(complexity_text("CPU (Eigen)", cpu))
    report.para(complexity_text("GPU (CUDA)", gpu))
    last = gpu[SIZES[-1]] / gpu[SIZES[-2]]
    if 7 <= last <= 9:
        report.para(
            f"На последнем удвоении ({SIZES[-2]}→{SIZES[-1]}) время GPU выросло в {ru(last, 2)} "
            "раза, что близко к 8: на больших размерах производительность перестала расти и "
            "проявляется кубическая зависимость. На меньших размерах время растёт медленнее, "
            "поскольку вместе с объёмом работы увеличивается загрузка устройства.")
    for key, label in (("matmul_eigen", "CPU"), ("matmul_cuda", "GPU")):
        fit = fits.get(key, {})
        if "coef" in fit and "rms" in fit:
            report.para(f"Аппроксимация Google Benchmark для {label}: t ≈ "
                        f"{scientific(fit['coef'])}·N³ мс, относительное среднеквадратичное отклонение "
                        f"{ru(100 * fit['rms'], 1)} %.")

    faster = [n for n in SIZES if speedup[n] > 1]
    if not faster:
        report.para("Ни на одном из размеров GPU не превзошла CPU: накладные расходы и обращения "
                    "наивного кёрнела к глобальной памяти не окупаются.")
    elif len(faster) == len(SIZES):
        report.para("GPU быстрее CPU на всех исследованных размерах.")
    else:
        slower = ", ".join(str(n) for n in SIZES if speedup[n] <= 1)
        report.para(f"GPU быстрее CPU при N = {', '.join(map(str, faster))} и не быстрее при "
                    f"N = {slower}.")

    report.para(
        f"При N = {SIZES[0]} число арифметических операций равно всего {2 * SIZES[0] ** 3}, а "
        f"сетка состоит из одного блока 16×16. Измеренное время GPU ({sig(gpu[SIZES[0]] * 1000)} "
        "мкс) на малых размерах, вероятно, определяется в основном постоянными расходами на "
        "запуск кёрнела и недостаточной загрузкой устройства. Выделение и копирование памяти в это время не "
        "входят. CPU в этом режиме работает с данными из кэша и не тратит время на запуск.")

    best = max(speedup, key=speedup.get)
    text = (f"Максимальное ускорение равно {sig(speedup[best])} и достигнуто при N = {best}. "
            f"Производительность GPU изменяется от {sig(min(flops['gpu'].values()))} до "
            f"{sig(max(flops['gpu'].values()))} GFLOPS, CPU – от "
            f"{sig(min(flops['cpu'].values()))} до {sig(max(flops['cpu'].values()))} GFLOPS.")
    if best != SIZES[-1]:
        text += (f" При N = {SIZES[-1]} ускорение снижается до {sig(speedup[SIZES[-1]])}.")
    report.para(text)


def memory_analysis(report, times, hardware):
    """Сравнение с паспортной пропускной способностью памяти и объёмом L2."""
    bandwidth, l2_kb = hardware.get("gpu_bandwidth"), hardware.get("gpu_l2_kb")
    gpu = times["matmul_cuda"]
    flops = {n: 2 * n ** 3 / gpu[n] / 1e6 for n in SIZES}
    if bandwidth:
        n = SIZES[-1]
        demand = 8 * n ** 3 / (gpu[n] * 1e-3) / 1e9
        text = (f"Если считать, что все 2N³ чтений по 4 байта идут в видеопамять, то при N = {n} "
                f"потребовалась бы скорость {sig(demand)} ГБ/с при паспортной пропускной "
                f"способности {sig(bandwidth)} ГБ/с [1].")
        if demand > bandwidth:
            text += (f" Это в {ru(demand / bandwidth, 1)} раза больше возможного, следовательно, "
                     "значительная часть обращений обслуживается кэшами или объединяется внутри "
                     "warp (например, все нити одной строки блока читают один элемент A).")
        report.para(text)
    if l2_kb:
        fits = [n for n in SIZES if 8 * n * n <= l2_kb * 1024]
        larger = [n for n in SIZES if n not in fits]
        if fits and larger:
            small, big = fits[-1], larger[0]
            report.para(
                f"Исходные матрицы занимают 8N² байт: при N = {small} это {8 * small ** 2 // 1024} "
                f"КБ, что помещается в кэш L2 видеокарты ({l2_kb} КБ), а при N = {big} – "
                f"{8 * big ** 2 // 1024} КБ, что уже превышает его. Производительность GPU на этих "
                f"размерах равна {sig(flops[small])} и {sig(flops[big])} GFLOPS."
                + (" Прекращение роста вероятно связано с выходом данных за пределы L2; для "
                   "проверки нужно профилирование." if flops[big] <= flops[small] else ""))


MEMORY_TEXT = (
    "Ограничения наивной реализации связаны с памятью. Каждая нить читает 2N элементов из "
    "глобальной памяти, то есть всего около 2N³ чтений, и разделяемая память не используется "
    "для повторного применения данных. Нити, соседние по оси x, на одном шаге читают соседние "
    "элементы B, но каждая нить проходит столбец матрицы B с шагом в N элементов, что при "
    "больших N может ухудшать использование кэша. Блочный алгоритм с разделяемой памятью позволил бы "
    "сократить число обращений к глобальной памяти.")


# ---------------------------------------------------------------- отчёт

def build(args):
    system = json.loads(Path(args.system).read_text(encoding="utf-8")) if args.system else {}
    hardware_path = Path(args.hardware)
    hardware = (json.loads(hardware_path.read_text(encoding="utf-8"))
                if hardware_path.exists() else {})
    bench = load_bench(args.bench) if args.bench else None
    tests = load_tests(args.tests) if args.tests else None

    figures = [None, None]
    if bench:
        context, times, fits, repetitions, spread = bench
        gpu, cpu = times["matmul_cuda"], times["matmul_eigen"]
        folder = Path(args.output).resolve().parent / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        figures = [folder / "complexity.png", folder / "speedup.png"]
        plot(figures[0], "Real Complexity", "Time, ms",
             [(CPU_NAME, [cpu[n] for n in SIZES]), (GPU_NAME, [gpu[n] for n in SIZES])])
        plot(figures[1], f"Speedup: {GPU_NAME} vs {CPU_NAME}", "Speedup",
             [("Speedup", [cpu[n] / gpu[n] for n in SIZES])])

    report = Report()
    title_page(report, args)

    report.heading("1 Цель работы")
    report.para("Закрепить базовые навыки программирования CUDA и освоить работу с двумерными "
                "сетками нитей на примере наивного умножения матриц с использованием паттерна "
                "data + view.")
    report.para("Ссылка на репозиторий с полной реализацией: ",
                args.repo or REPOSITORY,
                align=WD_ALIGN_PARAGRAPH.LEFT)

    report.heading("2 Реализация основных классов и CUDA-кёрнела")
    report.para("Проект собирается с помощью CMake и Ninja (стандарт C++20). Класс Data<AtomT> "
                "(библиотека work1_core) по идиоме RAII владеет памятью устройства. Реализация "
                "второй работы собрана в статическую библиотеку work2_core, тесты и бенчмарки "
                "вынесены в отдельные цели сборки.")
    report.para("Класс MatrixView<AtomT> (листинг 1) представляет матрицу в памяти устройства с "
                "построчным хранением (row-major). Он хранит только указатель и размеры, не "
                "управляет памятью и является тривиально-копируемым, что проверяется через "
                "static_assert.")
    report.listing(1, "Класс MatrixView<AtomT> (matrix_view.cuh)",
                   source("work2/core/include/hsys/matrix_view.cuh", "matrix_view"))
    report.para("Класс Matrix<AtomT> (листинг 2) является фасадом: агрегирует данные через "
                "std::shared_ptr<Data<AtomT>> и содержит собственный MatrixView<AtomT>. Копии "
                "матрицы разделяют данные, а память освобождается при уничтожении последней "
                "из них.")
    report.listing(2, "Класс Matrix<AtomT> (matrix.cuh)",
                   source("work2/core/include/hsys/matrix.cuh", "matrix"))
    report.para("Кёрнел kernel_matmul_naive (листинг 3) получает три представления по значению. "
                "Используется двумерная сетка с блоками 16×16: каждая нить вычисляет один элемент "
                "результата, накапливая сумму в регистре; лишние нити крайних блоков завершаются "
                "по проверке границ. Запуск вынесен в функцию matmul_naive, не выделяющую память, "
                "а operator* выделяет результат и вызывает её.")
    kernel_file = "work2/core/src/matmul.cu"
    report.listing(3, "Кёрнел, функция запуска и operator*",
                   source(kernel_file, "kernel") + "\n"
                   + source(kernel_file, "launch") + "\n"
                   + source("work2/core/src/matrix_product.cu", "operator"))

    report.heading("3 Тестирование")
    report.para("Модульные тесты написаны на Google Test. С помощью ::testing::Combine заданы все "
                "комбинации m, k, n из множества {1, 2, 3, 127, 128, 129, 512} для матриц "
                "A (m × k) и B (k × n) – 343 набора. Дополнительно проверяются копирование и "
                "перемещение Data, разделение данных копиями Matrix, пустые матрицы и исключение "
                "при несовместимых размерах.")
    report.para("Eigen::MatrixXf по умолчанию хранит элементы по столбцам, поэтому при обмене с "
                "устройством выполняется преобразование в Eigen::RowMajor. Результат сравнивается "
                "с произведением Eigen методом isApprox с точностью 1e-5. Этот метод проверяет "
                "норму разности относительно меньшей из норм сравниваемых матриц, то есть порог "
                "фактически относительный.")
    if tests is None:
        report.para(("todo", "[Результат запуска тестов появится после передачи --tests]"))
    elif tests["failed"] or tests["skipped"] or not tests["total"]:
        report.para(("todo", f"Запущено тестов: {tests['total']}, не пройдено: {tests['failed']}, "
                             f"пропущено: {tests['skipped']}. Перед сдачей устраните причины."))
    else:
        report.para(f"Запущено тестов: {tests['total']} (из них по размерам матриц: "
                    f"{tests['sized']}). Все тесты пройдены успешно.")

    if args.leak_log:
        log = Path(args.leak_log).read_text(encoding="utf-8", errors="replace")
        found = re.findall(r"=+ (LEAK SUMMARY:.*|ERROR SUMMARY:.*)", log)
        summary = "; ".join(line.strip() for line in found)
        clean = (any(line.startswith("ERROR SUMMARY: 0 errors") for line in found)
                 and any("0 bytes leaked" in line for line in found))
        text = ("Проверка утилитой compute-sanitizer (--leak-check full): "
                f"{summary or 'итоговая строка в журнале не найдена'}.")
        report.para(text if clean else ("todo", text))

    report.heading("4 Результаты бенчмарков и графики")
    if bench:
        gpu_info = system.get("gpu") or command_output(
            "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
        caches = ", ".join(
            f"L{c['level']}{'d' if c['type'] == 'Data' else ''} {c['size'] // 1024} КБ"
            for c in context.get("caches", []) if c["type"] != "Instruction")
        software = [f"Google Benchmark {context['library_version']}"
                    if context.get("library_version") else "",
                    f"CUDA {system['nvcc']}" if system.get("nvcc") else "",
                    system.get("os", "")]
        hardware_text = [
            "Измерения выполнены на компьютере с процессором ",
            system.get("cpu") or ("todo", "[модель процессора]"),
            f" (логических ядер: {context['num_cpus']}, {context['mhz_per_cpu']} МГц"
            f"{', кэш: ' + caches if caches else ''}) и видеокартой ",
            gpu_info or ("todo", "[модель видеокарты]"),
            f" ({', '.join(s for s in software if s)}). "]
    else:
        hardware_text = ["Измерения выполнены на компьютере: ",
                         ("todo", "[процессор и видеокарта]"), ". "]
    report.para(
        *hardware_text,
        "Размеры матриц: N × N, N ∈ {16, 32, 64, 128, 256, 512, 1024}, тип float. Время CUDA "
        "измеряется через CUDA Events API (ручной режим Google Benchmark): интервал охватывает "
        "только выполнение matmul_naive, которую вызывает operator*; выделение, копирование и "
        "освобождение памяти, а также прогревочный запуск вынесены за цикл. Для Eigen результат "
        "пишется в заранее выделенную матрицу через noalias(); вычисление однопоточное (OpenMP "
        "не подключён), используются инструкции AVX2.")
    report.listing(4, "Измерение времени CUDA (bench_matmul_cuda.cpp)",
                   source("work2/benchmarks/src/bench_matmul_cuda.cpp", "benchmark"))

    header = ["N", "CUDA, мс", "Eigen, мс", "Ускорение", "GPU, GFLOPS", "CPU, GFLOPS"]
    if bench:
        rows = [[str(n), sig(gpu[n]), sig(cpu[n]), sig(cpu[n] / gpu[n]),
                 sig(2 * n ** 3 / gpu[n] / 1e6), sig(2 * n ** 3 / cpu[n] / 1e6)] for n in SIZES]
        note = (f"В таблице 1 приведены медианы по {repetitions} повторам."
                if repetitions > 1 else "Результаты приведены в таблице 1.")
    else:
        rows = [[str(n), "…", "…", "…", "…", "…"] for n in SIZES]
        note = "Результаты приведены в таблице 1."
    if bench:
        share, name, size = spread
        device = "CUDA" if name == "matmul_cuda" else "Eigen"
        if repetitions > 1:
            note += (f" Наибольший разброс между повторами, (макс − мин) / медиана, равен "
                     f"{ru(100 * share, 0)} % ({device}, N = {size}).")
    report.para(note + " Графики показаны на рисунках 1 и 2.")
    report.table(1, "Время умножения матриц и ускорение", header, rows)
    report.figure(1, "Реальная вычислительная сложность", figures[0])
    report.figure(2, "Ускорение CUDA (GPU) относительно Eigen (CPU)", figures[1])

    report.heading("5 Анализ результатов и сравнение с теорией")
    report.para("Умножение квадратных матриц по определению требует N³ умножений и около N³ "
                "сложений, то есть 2N³ операций и сложность O(N³). Удвоение N должно увеличивать "
                "время примерно в 8 раз. Для GPU при числе нитей, одновременно исполняемых "
                "устройством, P оценка имеет вид O(N³ / P) плюс постоянные расходы на запуск: "
                "параллелизм меняет коэффициент, но не показатель степени при больших N.")
    if bench:
        analysis(report, times, fits)
    else:
        report.para(("todo", "[Разбор измеренных значений формируется автоматически после "
                             "передачи --bench]"))
    if bench:
        memory_analysis(report, times, hardware)
    report.para(MEMORY_TEXT)

    report.heading("6 Вывод")
    report.para("Реализованы шаблонные классы MatrixView и Matrix по паттерну data + view, наивный "
                "кёрнел kernel_matmul_naive на двумерной сетке нитей и оператор operator*. "
                "Подготовлены модульные тесты Google Test с эталоном Eigen и бенчмарки Google "
                "Benchmark с измерением времени через CUDA Events.")
    if tests and tests["total"] and not (tests["failed"] or tests["skipped"]):
        report.para(f"Корректность подтверждена прохождением всех тестов ({tests['total']}).")
    if bench:
        speedup = {n: cpu[n] / gpu[n] for n in SIZES}
        best = max(speedup, key=speedup.get)
        report.para(
            f"Оценки показателя степени по большим размерам составили "
            f"{ru(exponent(gpu, SIZES[-4:]), 2)} для GPU и {ru(exponent(cpu, SIZES[-4:]), 2)} для "
            f"CPU при теоретическом значении 3. Наибольшее ускорение – {sig(speedup[best])} "
            f"при N = {best}.")
    else:
        report.para(("todo", "[Количественные выводы появятся после измерений]"))

    if bench and hardware.get("sources"):
        report.heading("Список использованных источников")
        report.para("1 " + hardware["sources"][0], align=WD_ALIGN_PARAGRAPH.LEFT)

    report.doc.save(args.output)
    print(f"Отчёт сохранён: {args.output}")
    if bench and context.get("library_build_type") == "debug":
        print("ВНИМАНИЕ: библиотека Google Benchmark собрана в Debug, повторите замеры в Release.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", help="JSON-файл Google Benchmark")
    parser.add_argument("--tests", help="XML-файл Google Test")
    parser.add_argument("--system", help="JSON с моделями CPU и GPU (создаёт run.py)")
    parser.add_argument("--leak-log", help="журнал compute-sanitizer")
    parser.add_argument("--hardware", default=HARDWARE,
                        help="паспортные характеристики оборудования")
    parser.add_argument("--student", help="ФИО для титульного листа")
    parser.add_argument("--group", help="номер группы")
    parser.add_argument("--repo", help="ссылка на репозиторий")
    parser.add_argument("-o", "--output", default="report.docx")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
