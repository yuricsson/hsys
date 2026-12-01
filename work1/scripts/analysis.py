"""Interpretation of the measurements. Every statement depends on the data."""

from results import BYTES_PER_ELEMENT, bandwidth, fit_model, model_time


def num(value, digits=3):
    """A number with `digits` significant digits and a decimal comma."""
    if value == 0:
        return "0"
    if abs(value) >= 10 ** digits:
        return f"{value:,.0f}".replace(",", " ")
    text = f"{value:.{digits}g}"
    if "e" in text:
        text = f"{value:.10f}".rstrip("0")
    return text.replace(".", ",")


def size(n):
    return f"{n:,}".replace(",", " ")


def crossover(results):
    """Index from which the GPU stays faster than the CPU, or None."""
    index = None
    for i in range(len(results.sizes) - 1, -1, -1):
        if results.speedup[i] <= 1:
            break
        index = i
    return index


def cache_bytes(context, level):
    for cache in context.get("caches", []):
        if cache.get("level") == level and cache.get("type") != "Instruction":
            return cache.get("size")
    return None


def memory_levels(results):
    """Eigen bandwidth grouped by the memory level that holds the arrays."""
    limits = [(f"кэш L{level}", cache_bytes(results.context, level))
              for level in (1, 2, 3)]
    groups = {}
    for n, seconds in zip(results.sizes, results.cpu):
        total = BYTES_PER_ELEMENT * n
        name = next((name for name, limit in limits
                     if limit and total <= limit), "оперативная память")
        groups.setdefault(name, []).append((n, bandwidth(n, seconds)))
    parts = []
    for name, points in groups.items():
        sizes = ", ".join(size(n) for n, _ in points)
        rates = [rate for _, rate in points]
        values = (num(rates[0]) if len(rates) == 1
                  else f"{num(min(rates))}–{num(max(rates))}")
        limit = dict(limits).get(name)
        volume = f" ({size(limit // 1024)} КБ)" if limit else ""
        parts.append(f"{name}{volume}, n = {sizes} — {values} ГБ/с")
    return "; ".join(parts)


def paragraphs(results, gpu_peak=None, cpu_peak=None, gpu_l2_kb=None):
    sizes, gpu, cpu = results.sizes, results.gpu, results.cpu
    speedup = results.speedup
    latency, rate = fit_model(results)
    last = sizes[-1]
    gpu_ref = " [1]" if cpu_peak else ""
    text = []

    text.append(
        f"Модель проверяется по измерениям: накладные расходы T₀ оценены как "
        f"медиана времени GPU при n ≤ 512 и равны {num(latency * 1e6)} мкс, "
        f"а пропускная способность B, найденная по точке n = {size(last)}, "
        f"равна {num(rate / 1e9)} ГБ/с. Совпадение модели с измерениями в "
        f"этих точках следует из способа оценки, поэтому о её качестве судят "
        f"по промежуточным размерам.")

    middle = [(n, t / model_time(n, latency, rate) - 1)
              for n, t in zip(sizes[:-1], gpu[:-1]) if n > 512]
    if middle:
        worst_n, worst = max(middle, key=lambda item: abs(item[1]))
        sentence = (
            f"Наибольшее отклонение на промежуточных размерах составляет "
            f"{num(abs(worst) * 100, 2)} % при n = {size(worst_n)}: измеренное "
            f"время {'больше' if worst > 0 else 'меньше'} расчётного.")
        others = [abs(d) for n, d in middle if n != worst_n]
        if others:
            sentence += (f" На остальных промежуточных размерах отклонение не "
                         f"превышает {num(max(others) * 100, 2)} %.")
        if worst < -0.1:
            sentence += (
                " Вероятная причина в том, что формула (1) складывает "
                "накладные расходы и время пересылки, хотя на практике они "
                "могут частично перекрываться.")
            inputs = 8 * worst_n
            if gpu_l2_kb and inputs <= gpu_l2_kb * 1024:
                sentence += (
                    f" Кроме того, оба входных массива "
                    f"({num(inputs / 2 ** 20)} МБ) помещаются в кэш L2 "
                    f"видеокарты ({size(gpu_l2_kb)} КБ{gpu_ref}), поэтому "
                    f"чтение может выполняться быстрее, чем из видеопамяти.")
            sentence += " Отдельно эти предположения не проверялись."
        text.append(sentence)

    growth_n = sizes[-1] / sizes[-2]
    sentence = (
        f"При увеличении n в {num(growth_n)} раз (от {size(sizes[-2])} до "
        f"{size(last)}) время CUDA выросло в {num(gpu[-1] / gpu[-2])} раза, "
        f"время Eigen — в {num(cpu[-1] / cpu[-2])} раза, что соответствует "
        f"линейной сложности O(n) на больших размерах.")
    if {"cuda_vecadd", "eigen_vecadd"} <= results.fits.keys():
        g_slope, g_rms = results.fits["cuda_vecadd"]
        c_slope, c_rms = results.fits["eigen_vecadd"]
        sentence += (
            f" Аппроксимация Google Benchmark зависимостью T = k·n даёт для "
            f"CUDA k = {num(g_slope * 1e9)} нс (среднеквадратичное отклонение "
            f"{num(g_rms * 100, 2)} %), для Eigen k = {num(c_slope * 1e9)} нс "
            f"({num(c_rms * 100, 2)} %).")
        if g_rms > 2 * c_rms:
            sentence += (" Большее отклонение для CUDA объясняется тем, что в "
                         "этой зависимости нет постоянного слагаемого T₀.")
    text.append(sentence)

    index = crossover(results)
    if index is None:
        text.append(
            f"На наибольшем размере n = {size(last)} видеокарта не быстрее "
            f"процессора (ускорение {num(speedup[-1])}), то есть выигрыш от "
            f"переноса операции на GPU в этом эксперименте не получен.")
    elif index == 0:
        text.append("Видеокарта оказалась быстрее процессора на всех "
                    "измеренных размерах.")
    else:
        text.append(
            f"До n = {size(sizes[index - 1])} включительно преимущества GPU "
            f"нет (ускорение {num(speedup[index - 1])}), а начиная с n = "
            f"{size(sizes[index])} видеокарта быстрее (ускорение "
            f"{num(speedup[index])}). Точка пересечения графиков лежит между "
            f"этими размерами. На малых векторах время GPU почти не зависит "
            f"от n: оно определяется запуском кёрнела и работой с событиями, "
            f"а не арифметикой, и большинство вычислительных блоков "
            f"простаивает.")

    noisy = [(n, low, high) for n, (low, high), median
             in zip(sizes, results.gpu_range, gpu)
             if (high - low) / median > 0.1]
    if noisy:
        details = "; ".join(
            f"при n = {size(n)} — от {num(low * 1e6)} до {num(high * 1e6)} мкс"
            for n, low, high in noisy)
        text.append(
            f"Разброс повторных измерений GPU превышает 10 % только в "
            f"следующих случаях: {details}. Использование медианы уменьшает "
            f"влияние таких выбросов.")

    text.append(
        f"Эффективная пропускная способность Eigen зависит от того, где "
        f"помещаются три массива: {memory_levels(results)}. С переходом к "
        f"более медленному уровню памяти скорость снижается. На самых малых "
        f"размерах заметны накладные расходы самого цикла измерения.")

    sentence = (
        f"С ростом n накладные расходы перестают влиять на результат, и "
        f"ускорение стремится к отношению эффективных пропускных способностей "
        f"B_GPU / B_CPU: оно равно {num(speedup[-2])} при n = "
        f"{size(sizes[-2])} и {num(speedup[-1])} при n = {size(last)}. "
        f"Наибольшее ускорение — {num(max(speedup))} при n = "
        f"{size(sizes[speedup.index(max(speedup))])}.")
    text.append(sentence)

    if gpu_peak:
        achieved = bandwidth(last, gpu[-1])
        text.append(
            f"Паспортная пропускная способность памяти видеокарты равна "
            f"{num(gpu_peak)} ГБ/с{gpu_ref}, что даёт нижнюю теоретическую "
            f"оценку времени при n = {size(last)}: "
            f"{num(BYTES_PER_ELEMENT * last / gpu_peak / 1e9 * 1e6)} мкс. "
            f"Измерено {num(gpu[-1] * 1e6)} мкс, то есть достигнуто "
            f"{num(achieved / gpu_peak * 100)} % пиковой пропускной "
            f"способности.")
    if gpu_peak and cpu_peak:
        achieved_cpu = bandwidth(last, cpu[-1])
        text.append(
            f"Для процессора паспортное значение равно {num(cpu_peak)} ГБ/с "
            f"[2], оценка времени снизу — "
            f"{num(BYTES_PER_ELEMENT * last / cpu_peak / 1e9 * 1e6)} мкс, "
            f"измерено {num(cpu[-1] * 1e6)} мкс "
            f"({num(achieved_cpu / cpu_peak * 100)} % пика). Отношение "
            f"паспортных значений равно {num(gpu_peak / cpu_peak)}, а "
            f"измеренное ускорение — {num(speedup[-1])}: один поток "
            f"процессора использует меньшую долю пропускной способности "
            f"своей памяти, чем видеокарта. Кроме того, обычная запись в "
            f"кэшируемую память процессора может требовать предварительного "
            f"чтения строки кэша (16 байт на элемент вместо 12), и тогда "
            f"фактический обмен с памятью выше расчётного.")
    return text


def conclusion(results):
    index = crossover(results)
    best = max(results.speedup)
    if index is None:
        return ("В проведённом эксперименте выигрыш видеокарты на наибольшем "
                "размере вектора не получен.")
    start = ("на всех измеренных размерах" if index == 0
             else f"начиная с n = {size(results.sizes[index])}")
    last = results.sizes[-1]
    return (
        f"Измерения согласуются с линейной сложностью операции и оценкой по "
        f"пропускной способности памяти. На малых векторах быстрее процессор "
        f"из-за накладных расходов на запуск кёрнела, а GPU быстрее {start}. "
        f"Наибольшее ускорение составило {num(best)} раза; при n = "
        f"{size(last)} эффективная пропускная способность равна "
        f"{num(bandwidth(last, results.gpu[-1]))} ГБ/с для GPU и "
        f"{num(bandwidth(last, results.cpu[-1]))} ГБ/с для CPU.")
