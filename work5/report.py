"""Build the practical-work report and export medians from Google Benchmark."""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from textwrap import dedent
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parent
SIZES = [8 << exponent for exponent in range(29)]
BLUE = colors.HexColor("#174c84")
RED = colors.HexColor("#ad4425")
GRID = colors.HexColor("#dce3e9")


def load_measurements(path):
    results = {}
    for row in json.loads(path.read_text(encoding="utf-8"))["benchmarks"]:
        match = re.fullmatch(r"benchmark_reduction/(NoBr|Br)/(\d+)/manual_time_median",
                             row["name"])
        if match and not row.get("error_occurred", False):
            method, size = match.groups()
            us = {"ns": 0.001, "us": 1, "ms": 1000, "s": 1e6}[row["time_unit"]]
            results[method, int(size)] = row["real_time"] * us
    expected = {(method, size) for method in ("NoBr", "Br") for size in SIZES}
    if results.keys() != expected or any(time <= 0 for time in results.values()):
        raise ValueError("Both series must contain positive medians for all 29 sizes")
    return results


def save_csv(path, measurements):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elements", "bytes", "nobr_us", "br_us", "speedup", "nobr_GB_s", "br_GB_s"])
        for size in SIZES:
            no_br, br = (measurements[method, size] for method in ("NoBr", "Br"))
            writer.writerow([size, size * 4, no_br, br, no_br / br,
                             size * 0.004 / no_br, size * 0.004 / br])


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def integer(value):
    return f"{value:,}".replace(",", " ")


class Report:
    def __init__(self, path, font_path):
        for name, file in (("TNR", "times.ttf"), ("TNR-Bold", "timesbd.ttf"),
                           ("Mono", "consola.ttf")):
            pdfmetrics.registerFont(TTFont(name, str(font_path / file)))
        self.pdf = Canvas(str(path), pagesize=A4)
        self.pdf.setTitle("Практическая работа № 5. Параллельная редукция")
        self.width, self.height = A4
        self.left = 30 * mm
        self.right = self.width - 15 * mm
        self.body_width = self.right - self.left
        self.page = 1
        self.y = self.height - 20 * mm
        self.style = ParagraphStyle("Body", fontName="TNR", fontSize=14, leading=20,
                                    alignment=TA_JUSTIFY, firstLineIndent=12.5 * mm)

    def text(self, value):
        paragraph = Paragraph(value, self.style)
        _, height = paragraph.wrap(self.body_width, self.y)
        self.y -= height
        paragraph.drawOn(self.pdf, self.left, self.y)
        self.y -= 4

    def heading(self, value):
        self.y -= 17
        self.pdf.setFont("TNR-Bold", 14)
        self.pdf.drawString(self.left, self.y, value)
        self.y -= 8

    def label(self, value):
        self.y -= 13
        self.pdf.setFont("TNR", 11.5)
        self.pdf.drawString(self.left, self.y, value)
        self.y -= 5

    def code(self, source, first, last):
        lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith(first))
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith(last))
        block = dedent("\n".join(lines[start:end])).strip("\n")
        self.pdf.setFont("Mono", 9.5)
        for line in block.splitlines():
            if pdfmetrics.stringWidth(line, "Mono", 9.5) + 7 > self.body_width:
                raise ValueError(f"Code line exceeds the page width: {line}")
            self.y -= 12
            self.pdf.drawString(self.left + 7, self.y, line)
        self.y -= 7

    def finish_page(self):
        if self.y < 20 * mm:
            raise ValueError(f"Page {self.page} overflows at y={self.y}")
        if self.page > 1:
            self.pdf.setFont("TNR", 12)
            self.pdf.drawCentredString(self.width / 2, 12 * mm, str(self.page))
        self.pdf.showPage()
        self.page += 1
        self.y = self.height - 20 * mm

    def title_page(self):
        center = (self.left + self.right) / 2
        for y, line in zip((773, 755, 737, 719, 690, 672), (
            "Министерство науки и высшего образования РФ",
            "Федеральное государственное автономное",
            "образовательное учреждение высшего образования",
            "«СИБИРСКИЙ ФЕДЕРАЛЬНЫЙ УНИВЕРСИТЕТ»",
            "Институт космических и информационных технологий",
            "Кафедра «Высокопроизводительные вычисления»",
        )):
            self.pdf.setFont("TNR-Bold" if y == 719 else "TNR", 13)
            self.pdf.drawCentredString(center, y, line)
        self.pdf.setFont("TNR-Bold", 16)
        self.pdf.drawCentredString(center, 589, "ОТЧЁТ ПО ПРАКТИЧЕСКОЙ РАБОТЕ № 5")
        self.pdf.setFont("TNR", 14)
        self.pdf.drawCentredString(center, 562, "по дисциплине «Гибридные вычислительные системы»")
        self.pdf.drawCentredString(center, 536, "«Параллельная редукция. Программирование уровня варпа»")
        for y, role, name in ((421, "Преподаватель", "С. А. Тарасов"),
                              (369, "Студент", "")):
            self.pdf.setFont("TNR", 14)
            self.pdf.drawString(self.left, y, role)
            self.pdf.line(250, y - 4, 385, y - 4)
            if name:
                self.pdf.drawRightString(self.right, y, name)
            else:
                self.pdf.line(145, y - 4, 222, y - 4)
                self.pdf.line(412, y - 4, self.right, y - 4)
                self.pdf.setFont("TNR", 9)
                self.pdf.drawCentredString(184, y - 15, "номер группы")
                self.pdf.drawCentredString((412 + self.right) / 2, y - 15, "И. О. Фамилия")
            self.pdf.setFont("TNR", 9)
            self.pdf.drawCentredString(317.5, y - 15, "подпись, дата")
        self.pdf.setFont("TNR", 14)
        self.pdf.drawCentredString(center, 94, "Красноярск 2026")
        self.finish_page()

    def table(self, measurements):
        rows = [["Размер N", "NoBr, мкс", "Br, мкс", "Ускорение", "NoBr, ГБ/с", "Br, ГБ/с"]]
        selected = sorted(set(SIZES[::3]) | {131072, 262144, 2097152, SIZES[-1]})
        for size in selected:
            no_br, br = (measurements[method, size] for method in ("NoBr", "Br"))
            bandwidths = [size * 0.004 / time for time in (no_br, br)]
            rows.append([integer(size), number(no_br), number(br), number(no_br / br, 3),
                         *(number(value, 3 if value < 1 else 1) for value in bandwidths)])
        widths = [87, 72, 72, 73, 82, self.body_width - 386]
        table = Table(rows, colWidths=widths, rowHeights=[22] + [19] * (len(rows) - 1))
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "TNR"),
            ("FONTNAME", (0, 0), (-1, 0), "TNR-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 11),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("ALIGN", (0, 1), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("LINEBELOW", (0, 0), (-1, 0), 0.65, colors.black),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.black),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5f7")]),
        ]))
        _, height = table.wrap(self.body_width, self.y)
        self.y -= height
        table.drawOn(self.pdf, self.left, self.y)
        self.y -= 9

    def chart(self, measurements, speed=False):
        c = self.pdf
        left, right = self.left + 47, self.right - 12
        top, bottom = self.y - 27, self.y - 229
        if speed:
            ratios = [measurements["NoBr", n] / measurements["Br", n] for n in SIZES]
            low = math.floor((min(ratios) - 0.01) * 20) / 20
            high = math.ceil((max(ratios) + 0.01) * 20) / 20
            y_ticks = [i / 20 for i in range(round(low * 20), round(high * 20) + 1)]
            y_min, y_max = low, high
            scale = lambda value: value
            series = [(ratios, BLUE, False)]
            axis = "Ускорение NoBr / Br, раз"
        else:
            low = math.floor(math.log10(min(measurements.values())))
            high = math.ceil(math.log10(max(measurements.values())))
            y_ticks = [10 ** i for i in range(low, high + 1)]
            y_min, y_max = low, high
            scale = math.log10
            series = [([measurements[method, n] for n in SIZES], color, dashed)
                      for method, color, dashed in (("NoBr", BLUE, False), ("Br", RED, True))]
            axis = "Время, мкс"

        def x(index):
            return left + (right - left) * index / (len(SIZES) - 1)

        def y(value):
            return bottom + (top - bottom) * (scale(value) - y_min) / (y_max - y_min)

        c.setFont("TNR", 10)
        c.drawString(left, top + 11, axis)
        for value in y_ticks:
            c.setStrokeColor(GRID)
            c.setLineWidth(0.55)
            c.line(left, y(value), right, y(value))
            c.drawRightString(left - 7, y(value) - 3.5,
                              number(value, 2) if speed else integer(value))
        for index in range(0, len(SIZES), 4):
            c.setStrokeColor(GRID)
            c.line(x(index), bottom, x(index), top)
            exponent = str(index + 3)
            label_width = pdfmetrics.stringWidth("2", "TNR", 10)
            label_width += pdfmetrics.stringWidth(exponent, "TNR", 7)
            label_x = x(index) - label_width / 2
            c.drawString(label_x, bottom - 14, "2")
            c.setFont("TNR", 7)
            c.drawString(label_x + 5, bottom - 10, exponent)
            c.setFont("TNR", 10)
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.7)
        c.line(left, bottom, right, bottom)
        c.line(left, bottom, left, top)
        if speed and y_min <= 1 <= y_max:
            c.setDash(4, 3)
            c.setStrokeColor(colors.grey)
            c.line(left, y(1), right, y(1))
            c.setDash()
        c.drawCentredString((left + right) / 2, bottom - 31, "Число элементов N")

        for values, color, dashed in series:
            c.setStrokeColor(color)
            c.setFillColor(color)
            c.setLineWidth(1.05)
            if dashed:
                c.setDash(3, 2)
            for index in range(1, len(values)):
                c.line(x(index - 1), y(values[index - 1]), x(index), y(values[index]))
            c.setDash()
            for index, value in enumerate(values):
                if dashed:
                    c.rect(x(index) - 1.65, y(value) - 1.65, 3.3, 3.3, fill=0)
                else:
                    c.circle(x(index), y(value), 1.35, stroke=0, fill=1)
        c.setFillColor(colors.black)
        if not speed:
            c.setFillColor(BLUE)
            c.drawString(right - 102, top + 11, "● NoBr")
            c.setFillColor(RED)
            c.drawString(right - 47, top + 11, "□ Br")
            c.setFillColor(colors.black)
        self.y = bottom - 39


def build_report(path, measurements, fonts):
    report = Report(path, fonts)
    report.title_page()

    report.heading("1 Цель работы")
    report.text("Освоить разделяемую память и синхронизацию нитей CUDA на примере "
                "суммирования вектора. Сравнить блочную редукцию в разделяемой памяти "
                "с редукцией, использующей обмен регистрами внутри варпа.")
    report.text('Полный исходный код, тесты и замеры находятся в приложенном Git-репозитории '
                '<link href="hsys-pr05.bundle" color="#174c84"><u>hsys-pr05.bundle</u></link>. '
                'Команда восстановления репозитория приведена ниже.')
    report.label("git clone hsys-pr05.bundle")
    report.heading("2 Реализация кёрнелов")
    report.text("Обе функции принимают VectorView&lt;float&gt; по значению. Представление "
                "содержит указатель на данные GPU и число элементов. В сетке до 1024 блоков "
                "по 256 нитей. Каждая нить суммирует свои элементы с шагом, равным общему "
                "числу нитей сетки. Нить за границей вектора вносит нулевой вклад.")
    report.text("В NoBr нити записывают частичные суммы в массив из 256 элементов "
                "в разделяемой памяти. После начального барьера семь ступеней дерева "
                "сопровождаются барьерами. Последнюю пару складывает нить 0, которая "
                "прибавляет сумму блока к общему накопителю через atomicAdd.")
    report.label("Листинг 1 - Редукция через разделяемую память")
    report.code("core/src/vecred.cu", "__global__ void kernel_vecred_nobr", "template <unsigned Width>")
    report.finish_page()

    report.heading("2.1 Редукция внутри варпов")
    report.text("В Br каждый варп из 32 нитей выполняет пять шагов __shfl_down_sync [1]. "
                "Лидеры варпов записывают восемь сумм в разделяемую память. После одного "
                "барьера первые восемь нитей первого варпа сводят эти суммы за три шага. "
                "В вызовах с полной маской участвуют все 32 нити соответствующего варпа.")
    report.label("Листинг 2 - Редукция с обменом значениями регистров")
    report.code("core/src/vecred.cu", "template <unsigned Width>", "}  // namespace")
    report.heading("3 Тестирование")
    report.text("Для каждого кёрнела проверены размеры 1, 2, 3, 127, 129, 512, 541 и 1037. "
                "При N = 262 149 отдельно проверена обработка элементов за первым проходом сетки. "
                "Эталон - Eigen::VectorXf::sum(), допуск EXPECT_NEAR - 10⁻⁴. "
                "Пройдены все 18 тестов. Compute Sanitizer завершил memcheck и synccheck "
                "с нулём ошибок. Утечек памяти не обнаружено.")
    report.finish_page()

    report.heading("4 Методика измерений")
    report.text("Эксперимент проведён в Release на NVIDIA GeForce GTX 1080 Ti (11 ГиБ), "
                "CUDA 12.9.41, Windows (WDDM), драйвер 581.57. Google Benchmark 1.9.1 "
                "измерял 29 размеров от 8 до 2 147 483 648 элементов. Вектор для верхней "
                "точки занимал 8 ГиБ видеопамяти.")
    report.text("В каждой итерации результат обнулялся до записи стартового события. "
                "Кёрнел и оба события ставились в один поток. После синхронизации конечного "
                "события время CUDA Events [2] передавалось через SetIterationTime. "
                "Выделение и освобождение памяти, заполнение входа и прогрев выполнялись "
                "вне измеряемого интервала. Обмена данными с хостом в интервале не было.")
    report.text("Для каждой пары «кёрнел, размер» взята медиана семи повторов. "
                "Эффективная скорость чтения определена как 4N / t. Исходные замеры "
                "приведены в bench.json, полная таблица - в medians.csv.")
    report.label("Таблица 1 - Время редукции, ускорение и эффективная скорость чтения")
    report.table(measurements)
    report.label("Листинг 3 - Измерение времени кёрнела с помощью CUDA Events")
    report.code("benchmarks/vecred_benchmark.cpp", "            HSYS_CUDA_CHECK(cudaEventRecord(start",
                "        }")
    report.finish_page()

    report.heading("5 Графики результатов")
    report.text("На рисунке 1 обе оси логарифмические. На рисунке 2 ось N логарифмическая, "
                "а пунктир на уровне 1,00 соответствует равному времени кёрнелов.")
    report.chart(measurements)
    report.label("Рисунок 1 - Зависимость времени редукции от числа элементов")
    report.y -= 27
    report.chart(measurements, speed=True)
    report.label("Рисунок 2 - Ускорение Br относительно NoBr")
    report.finish_page()

    speedup = {n: measurements["NoBr", n] / measurements["Br", n] for n in SIZES}
    peak_size = max(speedup, key=speedup.get)
    small_times = [time for (_, n), time in measurements.items() if n <= 65536]
    large = SIZES[-1]
    bandwidths = [large * 0.004 / measurements[method, large] for method in ("NoBr", "Br")]
    ratios = [speedup[n] for n in SIZES if n >= 2 ** 24]
    fit_points = [n for n in SIZES if 2 ** 24 <= n <= 2 ** 31]
    slopes = [statistics.linear_regression(
        [math.log2(n) for n in fit_points],
        [math.log2(measurements[method, n]) for n in fit_points]).slope
        for method in ("NoBr", "Br")]
    report.heading("6 Анализ результатов")
    report.text(
        f"При N ≤ 65 536 медианы лежат в пределах {number(min(small_times), 1)}-"
        f"{number(max(small_times), 1)} мкс. На этой части графика время слабо "
        "зависит от N. Постоянные издержки запуска и планирования в WDDM "
        "могут скрывать разницу между вариантами редукции небольших векторов."
    )
    report.text(
        f"Наибольшее измеренное ускорение составило {number(speedup[peak_size])} раза "
        f"при N = {integer(peak_size)}. Сокращение числа блочных барьеров с восьми "
        "до одного и запись только восьми промежуточных значений согласуются с "
        "преимуществом Br на нескольких соседних размерах. Одиночные точки "
        "с ускорением ниже единицы показывают, что выигрыш зависит от размера."
    )
    report.text(
        f"При N ≥ 16 777 216 ускорение находится в диапазоне {number(min(ratios))}-"
        f"{number(max(ratios))}. Наклоны log₂ t от log₂ N на этом участке равны "
        f"{number(slopes[0])} (NoBr) и {number(slopes[1])} (Br), что соответствует близкому "
        "к линейному росту. При 8 ГиБ эффективная скорость чтения составляет "
        f"{number(bandwidths[0], 1)} и {number(bandwidths[1], 1)} ГБ/с соответственно "
        "при паспортном пике 484 ГБ/с [3]. Сходство результатов согласуется с ростом "
        "стоимости чтения глобальной памяти, общего для двух алгоритмов."
    )
    report.text(
        "Теоретически чтение N элементов требует Θ(N) операций. Локальное дерево "
        "имеет глубину log₂ 256, а каждая нить суммирует до N / (256G) элементов "
        "с округлением вверх, где G - число блоков. Межблочное накопление выполняется G атомарными "
        "операциями. При ограничении G ≤ 1024 обе реализации имеют сложность Θ(N)."
    )
    report.heading("7 Вывод")
    report.text(
        f"Обе реализации подтвердили корректность на тестовых размерах. Br дал "
        f"наибольший выигрыш {number(speedup[peak_size])} раза. Для крупных векторов "
        "время обоих кёрнелов растёт примерно пропорционально объёму входа."
    )
    report.heading("Источники")
    for label, url in [
        ("[1] NVIDIA. CUDA C++ Programming Guide, Warp Shuffle Functions.",
         "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-shuffle-functions"),
        ("[2] NVIDIA. CUDA Runtime API, Event Management.",
         "https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__EVENT.html"),
        ("[3] NVIDIA. GeForce GTX 1080 Ti, технические характеристики.",
         "https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/products/10series/geforce-gtx-1080-ti.html"),
    ]:
        report.text(f'<link href="{url}" color="#174c84">{escape(label)}</link>')
    report.finish_page()
    report.pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    measurements = load_measurements(args.benchmark)
    build_report(args.pdf, measurements, args.fonts)
    save_csv(args.benchmark.with_name("medians.csv"), measurements)


if __name__ == "__main__":
    main()
