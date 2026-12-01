"""Generates the DOCX report. Without --benchmarks a draft is produced."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

import analysis
from analysis import num, size
from plot import COMPLEXITY, SPEEDUP, make_plots
from results import bandwidth, fit_model, load, model_time

CORE = Path(__file__).resolve().parents[1] / "core"
TEXT_FONT = "Times New Roman"
CODE_FONT = "Courier New"
INDENT = Mm(12.5)
PENDING = "[будет заполнено после запуска run.py на компьютере с GPU]"


def set_font(style, name, points):
    style.font.name = name
    style.font.size = Pt(points)
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attribute in list(fonts.attrib):
        del fonts.attrib[attribute]
    for attribute in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attribute), name)


def new_document():
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin, section.right_margin = Mm(30), Mm(10)
    section.top_margin, section.bottom_margin = Mm(20), Mm(20)

    normal = document.styles["Normal"]
    set_font(normal, TEXT_FONT, 14)
    layout = normal.paragraph_format
    layout.line_spacing = 1.5
    layout.space_before = layout.space_after = Pt(0)
    layout.first_line_indent = INDENT
    layout.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    heading = document.styles["Heading 1"]
    set_font(heading, TEXT_FONT, 14)
    heading.font.bold = True
    layout = heading.paragraph_format
    layout.first_line_indent = INDENT
    layout.space_before = layout.space_after = Pt(21)
    layout.line_spacing = 1.5
    layout.keep_with_next = True

    code = document.styles.add_style("Listing", 1)
    code.base_style = normal
    set_font(code, CODE_FONT, 10)
    layout = code.paragraph_format
    layout.first_line_indent = Mm(0)
    layout.line_spacing = 1.0
    layout.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Page numbers at the bottom centre; none on the title page.
    section.different_first_page_header_footer = True
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.first_line_indent = Mm(0)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    return document


def paragraph(document, text="", align=None, indent=True, bold=False,
              keep=False, style=None):
    result = document.add_paragraph(style=style)
    if text:
        result.add_run(text).bold = bold
    if align is not None:
        result.alignment = align
    if not indent:
        result.paragraph_format.first_line_indent = Mm(0)
    result.paragraph_format.keep_with_next = keep
    return result


def title_page(document, args):
    center = WD_ALIGN_PARAGRAPH.CENTER

    def line(text="", bold=False):
        item = paragraph(document, text, center, indent=False, bold=bold)
        item.paragraph_format.line_spacing = 1.0

    line("Министерство науки и высшего образования РФ")
    line("Федеральное государственное автономное")
    line("образовательное учреждение высшего образования")
    line("«СИБИРСКИЙ ФЕДЕРАЛЬНЫЙ УНИВЕРСИТЕТ»", bold=True)
    line()
    line("Институт космических и информационных технологий")
    line("Кафедра «Высокопроизводительные вычисления»")
    for _ in range(5):
        line()
    line("ОТЧЁТ ПО ПРАКТИЧЕСКОЙ РАБОТЕ № 1", bold=True)
    line("по дисциплине «Гибридные вычислительные системы»")
    line("«Базовые навыки программирования CUDA. Паттерн data + view»")
    for _ in range(5):
        line()

    table = document.add_table(rows=4, cols=3)
    rows = [
        ("Преподаватель", "_______________", "С.А. Тарасов"),
        ("", "подпись, дата", ""),
        (f"Студент {args.group}", "_______________", args.student),
        ("номер группы", "подпись, дата", ""),
    ]
    widths = (Mm(65), Mm(55), Mm(50))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            cell.width = widths[c]
            item = cell.paragraphs[0]
            item.paragraph_format.first_line_indent = Mm(0)
            item.paragraph_format.line_spacing = 1.0
            item.alignment = (WD_ALIGN_PARAGRAPH.LEFT if c == 0 else center)
            run = item.add_run(text)
            if r % 2:
                run.font.size = Pt(10)
    for _ in range(6):
        line()
    line("Красноярск 2026")
    document.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)


def source_listing(path, tag):
    code = (CORE / path).read_text(encoding="utf-8")
    pattern = rf"// \[listing:{tag}\]\n(.*?)// \[/listing\]"
    match = re.search(pattern, code, re.S)
    if not match:
        raise SystemExit(f"listing '{tag}' not found in {path}")
    return match.group(1).rstrip()


def listing(document, number, title, path, tag):
    caption = paragraph(
        document, f"Листинг {number} – {title} (work1/core/{path})",
        WD_ALIGN_PARAGRAPH.LEFT, indent=False, keep=True)
    caption.paragraph_format.space_before = Pt(12)
    caption.paragraph_format.line_spacing = 1.0
    caption.paragraph_format.space_after = Pt(6)
    block = paragraph(document, source_listing(path, tag), style="Listing")
    block.paragraph_format.space_after = Pt(12)


def formula(document, text, number):
    item = paragraph(document, indent=False)
    stops = item.paragraph_format.tab_stops
    stops.add_tab_stop(Mm(85), WD_TAB_ALIGNMENT.CENTER)
    stops.add_tab_stop(Mm(170), WD_TAB_ALIGNMENT.RIGHT)
    item.alignment = WD_ALIGN_PARAGRAPH.LEFT
    item.add_run(f"\t{text}\t({number})")
    item.paragraph_format.space_before = Pt(14)
    item.paragraph_format.space_after = Pt(14)


def border(cell, edges):
    properties = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        if edge in edges:
            element = OxmlElement(f"w:{edge}")
            element.set(qn("w:val"), edges[edge])
            element.set(qn("w:sz"), "4")
            borders.append(element)
    properties.append(borders)


def results_table(document, results):
    latency, rate = fit_model(results)
    header = ["Размер n", "CUDA, мкс", "Модель, мкс", "Eigen, мкс",
              "Ускорение", "ПСП GPU, ГБ/с", "ПСП CPU, ГБ/с"]
    rows = [header] + [
        [size(n), num(g * 1e6), num(model_time(n, latency, rate) * 1e6),
         num(c * 1e6), num(c / g), num(bandwidth(n, g)),
         num(bandwidth(n, c))]
        for n, g, c in zip(results.sizes, results.gpu, results.cpu)]

    caption = paragraph(
        document, "Таблица 1 – Время сложения векторов (float) и ускорение",
        WD_ALIGN_PARAGRAPH.LEFT, indent=False, keep=True)
    caption.paragraph_format.space_before = Pt(12)
    table = document.add_table(rows=len(rows), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [29, 24, 24, 24, 23, 23, 23]
    for r, row in enumerate(rows):
        properties = table.rows[r]._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if r == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            cell.width = Mm(widths[c])
            item = cell.paragraphs[0]
            item.paragraph_format.first_line_indent = Mm(0)
            item.paragraph_format.line_spacing = 1.0
            item.paragraph_format.keep_with_next = r < len(rows) - 1
            item.alignment = WD_ALIGN_PARAGRAPH.CENTER
            item.add_run(text).font.size = Pt(11)
            edges = {"left": "single", "right": "single"}
            if r == 0:
                edges.update(top="single", bottom="double")
            if r == len(rows) - 1:
                edges["bottom"] = "single"
            border(cell, edges)
    paragraph(document)


def figure(document, path, number, title):
    picture = paragraph(document, align=WD_ALIGN_PARAGRAPH.CENTER,
                        indent=False, keep=True)
    picture.paragraph_format.line_spacing = 1.0
    picture.add_run().add_picture(str(path), width=Mm(165))
    caption = paragraph(document, f"Рисунок {number} – {title}",
                        WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    caption.paragraph_format.space_after = Pt(12)


def test_summary(path):
    """Describes the Google Test XML report; never assumes success."""
    if not path:
        return f"Результаты запуска тестов: {PENDING}."
    root = ET.parse(path).getroot()
    total = int(root.get("tests", 0))
    failed = int(root.get("failures", 0)) + int(root.get("errors", 0))
    skipped = int(root.get("skipped", 0)) + int(root.get("disabled", 0))
    passed = total - failed - skipped
    return (f"Всего выполнено тестов: {total - skipped}, успешно пройдено: "
            f"{passed}, не пройдено: {failed}, пропущено: {skipped}.")


def tests_passed(path):
    if not path:
        return False
    root = ET.parse(path).getroot()
    return (int(root.get("tests", 0)) > 0
            and int(root.get("failures", 0)) == 0
            and int(root.get("errors", 0)) == 0)


def environment(results, system):
    context = results.context
    parts = []
    if system.get("cpu"):
        parts.append(f"процессор {system['cpu']}")
    if context.get("num_cpus"):
        parts.append(f"число логических ядер — {context['num_cpus']}")
    if system.get("gpu"):
        parts.append(f"видеокарта {system['gpu']}")
    if system.get("nvcc"):
        parts.append(f"компилятор NVCC {system['nvcc']}")
    if system.get("os"):
        parts.append(f"ОС {system['os']}")
    return ("Конфигурация вычислительной системы: " + ", ".join(parts) + "."
            if parts else "")


def build(args):
    results = load(args.benchmarks) if args.benchmarks else None
    system = (json.loads(Path(args.system).read_text(encoding="utf-8"))
              if args.system else {})
    hardware = (json.loads(Path(args.hardware).read_text(encoding="utf-8"))
                if args.hardware else {})
    document = new_document()
    title_page(document, args)

    def text(value):
        return paragraph(document, value)

    def heading(value):
        return document.add_heading(value, level=1)

    heading("1 Цель работы")
    text("Освоить базовые навыки программирования CUDA: работу с одномерными "
         "сетками нитей и динамической памятью устройства. Изучить паттерн "
         "проектирования data + view.")
    link = text(f"Ссылка на репозиторий с полным кодом проекта: {args.repo}")
    link.alignment = WD_ALIGN_PARAGRAPH.LEFT

    heading("2 Реализация основных классов и CUDA-кёрнела")
    text("Проект собирается с помощью CMake и Ninja (стандарт C++20). Код "
         "работы оформлен в виде статической библиотеки work1_core; модульные "
         "тесты (Google Test) и бенчмарки (Google Benchmark) являются "
         "отдельными целями сборки. Классы библиотеки — шаблоны, тип элемента "
         "ограничен концептом Numeric.")
    text("Класс Data (листинг 1) единолично владеет массивом в глобальной "
         "памяти устройства согласно идиоме RAII: память выделяется в "
         "конструкторе и освобождается в деструкторе. Копирование является "
         "глубоким, перемещение передаёт владение без обращения к устройству. "
         "Операторы присваивания построены на обмене содержимым, поэтому при "
         "ошибке копирования объект не изменяется. Коды ошибок CUDA "
         "преобразуются в исключения макросом HSYS_CUDA_CHECK.")
    listing(document, 1, "Класс Data", "include/hsys/data.cuh", "data")
    text("Класс VectorView (листинг 2) хранит только указатель и размер, "
         "памятью не владеет и является тривиально копируемым, что "
         "проверяется при компиляции. Поэтому его объекты передаются в кёрнел "
         "по значению.")
    listing(document, 2, "Класс VectorView", "include/hsys/vector_view.cuh",
            "view")
    text("Класс Vector (листинг 3) объединяет разделяемое владение объектом "
         "Data (std::shared_ptr) и собственное представление VectorView. Копии "
         "вектора разделяют один массив. Перемещённый вектор получает пустое "
         "представление, чтобы не обращаться к чужой памяти.")
    listing(document, 3, "Класс Vector", "include/hsys/vector.cuh", "vector")
    text("Кёрнел kernel_vecadd (листинг 4) запускается на одномерной сетке: "
         "блок содержит 256 нитей, число блоков равно n / 256 с округлением "
         "вверх, а условие i < n отсекает лишние нити последнего блока.")
    listing(document, 4, "Кёрнел kernel_vecadd", "src/vecadd.cu", "kernel")
    text("Функция add выполняет вычисления в заранее выделенный вектор, а "
         "operator+ (листинг 5) выделяет результат и вызывает её. Такое "
         "разделение позволяет измерять время вычислений без выделения памяти.")
    listing(document, 5, "Функция add и operator+", "src/vecadd.cu",
            "operator")

    heading("3 Тестирование")
    text("Модульные тесты написаны с использованием Google Test. Сложение "
         "проверяется для размеров n = {1, 2, 3, 127, 128, 129, 512, 1024, "
         "1029}, дополнительно для размеров 255, 256 и 257 на границе блока. "
         "Эталоном служит сумма векторов Eigen::VectorXf, результат "
         "сравнивается методом isApprox с точностью 10⁻⁶. Этот метод оценивает "
         "погрешность относительно нормы векторов, поэтому отдельно "
         "проверяется, что абсолютная погрешность каждого элемента не "
         "превышает 10⁻⁶. Исходные данные — псевдослучайные числа из отрезка "
         "[−1; 1] с фиксированным начальным значением генератора.")
    text("Кроме того, проверяются граничные случаи: пустые векторы, "
         "несовпадение размеров, совпадение операндов друг с другом и с "
         "результатом, цепочка сложений, типы float, double и int, "
         "копирование и перемещение объектов Data и Vector, ошибка выделения "
         "памяти.")
    text(test_summary(args.tests))
    if args.leak_log:
        log = Path(args.leak_log).read_text(encoding="utf-8", errors="replace")
        found = re.findall(r"=+ (LEAK SUMMARY:.*|ERROR SUMMARY:.*)", log)
        if found:
            text("Проверка утилитой compute-sanitizer (--leak-check full): "
                 + "; ".join(found) + ".")

    heading("4 Методика измерений и результаты")
    text("Измерения выполняются в конфигурации Release для размеров n = 8, 8², "
         "…, 8⁸. Время CUDA-кода измеряется с помощью CUDA Events API и "
         "передаётся в Google Benchmark в режиме ручного измерения времени. "
         "Векторы выделяются и заполняются до цикла измерений, там же "
         "выполняется разогревочный запуск кёрнела. Внутри измеряемого "
         "участка находится только функция add — вычислительная часть "
         "operator+. Вызов самого operator+ между событиями включил бы в "
         "результат время cudaMalloc. Для Eigen результат также выделен "
         "заранее (result.noalias() = a + b), компиляция выполнена с "
         "использованием векторных инструкций процессора, вычисления идут в "
         "одном потоке. Время запуска, записи событий и ожидания устройства "
         "частично входит в измерения GPU и заметно на малых размерах.")
    if results is None:
        text(f"Таблица измерений, графики и сведения о системе: {PENDING}.")
    else:
        text(f"Для каждой точки взята медиана по числу повторений, равному "
             f"{results.repetitions}. " + environment(results, system))
        text("Результаты приведены в таблице 1; столбец «Модель» содержит "
             "оценку по формуле (1), ПСП — эффективная пропускная способность "
             "памяти 12n / T.")
        results_table(document, results)
        plots = make_plots(results, args.out_dir)
        text("График реальной вычислительной сложности показан на рисунке 1, "
             "график ускорения — на рисунке 2. Обе оси логарифмические.")
        figure(document, plots[COMPLEXITY], 1,
               "График реальной вычислительной сложности")
        figure(document, plots[SPEEDUP], 2,
               "График ускорения CUDA относительно Eigen")

    heading("5 Анализ результатов и сравнение с теорией")
    text("Поэлементное сложение выполняет n операций, то есть имеет "
         "теоретическую сложность O(n). На один элемент типа float читается "
         "8 байт и записывается 4 байта при одной арифметической операции, "
         "поэтому на больших векторах скорость ограничивается пропускной "
         "способностью памяти. Время выполнения оценивается формулой")
    formula(document, "T(n) = T₀ + 12n / B,", 1)
    paragraph(document, "где T₀ – накладные расходы на запуск и "
              "синхронизацию, с;", indent=False)
    paragraph(document, "n – число элементов вектора;", indent=False)
    paragraph(document, "B – эффективная пропускная способность памяти, "
              "байт/с.", indent=False)
    if results is None:
        text(f"Интерпретация измерений: {PENDING}.")
    else:
        gpu_peak = hardware.get("gpu_bandwidth", args.gpu_bandwidth)
        for item in analysis.paragraphs(
                results, gpu_peak, hardware.get("cpu_bandwidth"),
                hardware.get("gpu_l2_kb")):
            text(item)

    heading("6 Вывод")
    summary = ("В ходе работы реализованы шаблонные классы Data, VectorView и "
               "Vector по паттерну data + view, кёрнел kernel_vecadd и "
               "operator+, разработаны модульные тесты и бенчмарки.")
    if tests_passed(args.tests):
        summary += (" Все выполненные тесты пройдены, результаты совпадают с "
                    "эталонными в пределах заданной точности.")
    text(summary)
    text(analysis.conclusion(results) if results else
         f"Выводы по производительности: {PENDING}.")

    if hardware.get("sources"):
        title = paragraph(document, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ",
                          WD_ALIGN_PARAGRAPH.CENTER, indent=False, bold=True)
        title.paragraph_format.page_break_before = True
        title.paragraph_format.space_after = Pt(21)
        for index, source in enumerate(hardware["sources"], 1):
            paragraph(document, f"{index} {source}", WD_ALIGN_PARAGRAPH.LEFT)

    document.save(args.out)
    print(f"report written to {args.out}")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--benchmarks", help="Google Benchmark JSON")
    result.add_argument("--tests", help="Google Test XML")
    result.add_argument("--system", help="system.json written by run.py")
    result.add_argument("--leak-log", help="compute-sanitizer log")
    result.add_argument("--student", default="______________")
    result.add_argument("--group", default="ЗКИ__-__")
    result.add_argument("--repo", default="______________________________")
    result.add_argument("--gpu-bandwidth", type=float,
                        help="peak GPU memory bandwidth from the spec, GB/s")
    result.add_argument("--hardware",
                        help="JSON with hardware specifications and sources")
    result.add_argument("--out", default="report.docx")
    result.add_argument("--out-dir", default="results")
    return result


if __name__ == "__main__":
    build(parser().parse_args())
