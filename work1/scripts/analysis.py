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


def paragraphs(results, gpu_peak=None):
    sizes, gpu, cpu = results.sizes, results.gpu, results.cpu
    speedup = results.speedup
    latency, rate = fit_model(results)
    last = sizes[-1]
    text = []

    text.append(
        f"Модель проверяется по измерениям: накладные расходы T0 оценены как "
        f"медиана времени GPU при n ≤ 512 и равны {num(latency * 1e6)} мкс, "
        f"а пропускная способность B, найденная по точке n = {size(last)}, "
        f"равна {num(rate / 1e9)} ГБ/с. Совпадение модели с измерениями в "
        f"этих точках следует из способа оценки, поэтому о её качестве судят "
        f"по промежуточным размерам.")

    middle = [(n, (t - model_time(n, latency, rate))
               / model_time(n, latency, rate))
              for n, t in zip(sizes[:-1], gpu[:-1]) if n > 512]
    if middle:
        worst_n, worst = max(middle, key=lambda item: abs(item[1]))
        verdict = (
            "модель хорошо описывает измерения" if abs(worst) <= 0.2 else
            "модель задаёт общий ход зависимости, но не учитывает все "
            "эффекты (изменение частот видеокарты, заполнение её "
            "вычислительных блоков, работу кэшей и контроллера памяти)")
        text.append(
            f"Наибольшее отклонение на промежуточных размерах составляет "
            f"{num(abs(worst) * 100, 2)} % при n = {size(worst_n)} (измеренное "
            f"время {'больше' if worst > 0 else 'меньше'} расчётного), то есть "
            f"{verdict}.")

    growth_n = sizes[-1] / sizes[-2]
    text.append(
        f"При увеличении n в {num(growth_n)} раз (от {size(sizes[-2])} до "
        f"{size(last)}) время CUDA выросло в {num(gpu[-1] / gpu[-2])} раза, "
        f"время Eigen — в {num(cpu[-1] / cpu[-2])} раза. Линейной сложности "
        f"O(n) соответствует рост в {num(growth_n)} раз; отклонения от этого "
        f"значения объясняются постоянными накладными расходами и сменой "
        f"уровня иерархии памяти, из которого читаются данные.")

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
            f"{size(sizes[index])} видеокарта быстрее. Точка пересечения "
            f"графиков лежит между этими размерами. На малых векторах время "
            f"GPU определяется запуском кёрнела и синхронизацией, а не "
            f"арифметикой, поэтому большинство вычислительных блоков "
            f"простаивает.")

    cpu_rates = [bandwidth(n, t) for n, t in zip(sizes, cpu)]
    peak_index = max(range(len(sizes)), key=cpu_rates.__getitem__)
    caches = ", ".join(
        f"L{level} — {size(bytes_ // 1024)} КБ" for level in (1, 2, 3)
        if (bytes_ := cache_bytes(results.context, level)))
    sentence = (
        f"Эффективная пропускная способность Eigen максимальна при n = "
        f"{size(sizes[peak_index])} ({num(cpu_rates[peak_index])} ГБ/с, объём "
        f"трёх массивов {num(BYTES_PER_ELEMENT * sizes[peak_index] / 1024)} "
        f"КБ), а при n = {size(last)} (объём "
        f"{num(BYTES_PER_ELEMENT * last / 2 ** 20)} МБ) равна "
        f"{num(cpu_rates[-1])} ГБ/с.")
    if caches:
        sentence += f" Размеры кэшей процессора: {caches}."
    if cpu_rates[peak_index] > 1.5 * cpu_rates[-1]:
        sentence += (" Падение скорости связано с тем, что большие массивы не "
                     "помещаются в быстрые кэши, и производительность "
                     "ограничивается памятью.")
    text.append(sentence)

    limit = rate / 1e9 / cpu_rates[-1]
    sentence = (
        f"При больших n накладными расходами можно пренебречь, и ускорение "
        f"стремится к отношению пропускных способностей: S ≈ B_GPU / B_CPU = "
        f"{num(limit)}. Измеренное ускорение при n = {size(last)} равно "
        f"{num(speedup[-1])}, наибольшее — {num(max(speedup))} при n = "
        f"{size(sizes[speedup.index(max(speedup))])}.")
    text.append(sentence)

    if gpu_peak:
        achieved = bandwidth(last, gpu[-1])
        text.append(
            f"Паспортная пропускная способность памяти видеокарты равна "
            f"{num(gpu_peak)} ГБ/с, что даёт нижнюю теоретическую оценку "
            f"времени при n = {size(last)}: "
            f"{num(BYTES_PER_ELEMENT * last / gpu_peak / 1e9 * 1e6)} мкс. "
            f"Измерено {num(gpu[-1] * 1e6)} мкс, то есть достигнуто "
            f"{num(achieved / gpu_peak * 100)} % пиковой пропускной "
            f"способности.")
    return text


def conclusion(results):
    index = crossover(results)
    best = max(results.speedup)
    if index is None:
        return ("В проведённом эксперименте выигрыш видеокарты на наибольшем "
                "размере вектора не получен.")
    start = ("на всех измеренных размерах" if index == 0
             else f"начиная с n = {size(results.sizes[index])}")
    return (f"По результатам измерений GPU быстрее CPU {start}; наибольшее "
            f"ускорение составило {num(best)} раза.")
