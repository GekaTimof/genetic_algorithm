import argparse
import contextlib
import csv
import html
import io
import json
import math
import re
from pathlib import Path

from verify_results import read_csv, verify

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#1768ac", "#d1495b", "#218559", "#8c4bb3", "#e07a12", "#007f8b", "#915b36", "#d12b89", "#556b2f", "#555555", "#4499dd", "#ba4422", "#26723d", "#6a3893", "#b28c00", "#222222"]
NAMES = ["Base", "dt=25", "dt=50", "dt=200", "dt=500", "Migration=26/256", "Migration=50%", "Pm=1%", "Pm=10%", "Pm=20%", "A=0.1", "A=5", "A=10", "Pc=50%", "Pc=75%", "Combined"]


def configuration(directory):
    return dict(line.split("=", 1) for line in (directory / "config.cfg").read_text().splitlines())


def load_manifest(path):
    data = json.loads(path.read_text())
    assert all(item["status"] == "completed" for item in data.values()), path
    return data


def write_csv(path, values):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)


def chart(path, series, title, ylabel="Rastrigin f(x)", xlabel="Generation", logarithmic=True, note=None):
    all_points = [point for _, points in series for point in points]
    xs, ys = zip(*all_points)
    xmin, xmax = min(xs), max(xs)
    xmax = max(xmax, xmin + 1)
    transform = (lambda y: math.log10(max(y, 1e-12))) if logarithmic else (lambda y: y)
    ymin, ymax = min(map(transform, ys)), max(map(transform, ys))
    if not logarithmic:
        ymin = 0
    padding = max(0.05, (ymax - ymin) * 0.04)
    ymin, ymax = (ymin - padding if logarithmic else 0), ymax + padding
    def point(x, y):
        return 115 + 870 * (x - xmin) / (xmax - xmin), 535 - 450 * (transform(y) - ymin) / (ymax - ymin)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="660" viewBox="0 0 1320 660">', '<rect width="1320" height="660" fill="white"/><g font-family="sans-serif" font-size="14" fill="#222">', f'<text x="115" y="28" font-size="21">{html.escape(title)}</text>', f'<text x="115" y="57">{html.escape(ylabel)}{" (logarithmic axis)" if logarithmic else ""}</text>']
    for tick in range(6):
        x, y = 115 + 174 * tick, 535 - 90 * tick
        yvalue = ymin + (ymax - ymin) * tick / 5
        label = f"{10 ** yvalue:.3g}" if logarithmic else f"{yvalue:.4g}"
        parts.extend([f'<path d="M115 {y} H985" stroke="#ddd"/>', f'<text x="8" y="{y+5}">{label}</text>', f'<text x="{x-12}" y="563">{xmin+(xmax-xmin)*tick/5:.5g}</text>'])
    parts.append(f'<text x="480" y="604">{html.escape(xlabel)}</text>')
    for index, (name, points) in enumerate(series):
        color = COLORS[index % len(COLORS)]
        coordinates = " ".join(f"{px:.3f},{py:.3f}" for px, py in (point(x, y) for x, y in points))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coordinates}"/>')
        if len(points) <= 16:
            for x, y in points:
                px, py = point(x, y)
                parts.append(f'<circle cx="{px:.3f}" cy="{py:.3f}" r="4" fill="{color}"/>')
        y = 88 + index * 25
        parts.append(f'<path d="M1010 {y-5} h24" stroke="{color}" stroke-width="3"/><text x="1042" y="{y}">{html.escape(name)}</text>')
    if note is None:
        note = "Same seed and initial population; one run per p." if xlabel == "CUDA threads per block p" else "One run per configuration; distinct seeds. Curves are descriptive, not statistical estimates."
    parts.append(f'<text x="115" y="642" font-size="12">{note}</text></g></svg>')
    path.write_text("".join(parts), encoding="utf-8")


def report(output):
    classic_manifest = load_manifest(ROOT / "results/experiments/classic_full/manifest.json")
    suite = load_manifest(ROOT / "results/experiments/modified_suite/manifest.json")
    threads = load_manifest(ROOT / "results/benchmarks/threads_full/manifest.json")
    assert len(classic_manifest) == 1 and len(suite) == 16 and len(threads) == 5
    assert len({entry["summary"]["seed"] for entry in suite.values()}) == 16
    assert {int(entry["summary"]["experiment"]) for entry in suite.values()} == set(range(1, 17))
    output.mkdir(parents=True, exist_ok=True)
    plots, tables = output / "plots", output / "tables"
    plots.mkdir(exist_ok=True); tables.mkdir(exist_ok=True)
    audit = io.StringIO()
    all_entries = [*classic_manifest.values(), *suite.values(), *threads.values()]
    with contextlib.redirect_stdout(audit):
        for entry in all_entries:
            directory = ROOT / entry["result"]
            cfg = configuration(directory)
            assert int(cfg["dimensions"]) == 1000 and int(cfg["islands"]) == 16 and int(cfg["island_size"]) == 256
            assert int(cfg["generations"]) == 10000 and int(cfg["metrics_interval"]) == 100 and int(cfg["checkpoint_interval"]) == 1000
            assert len(list(directory.parent.glob("run_*/summary.csv"))) == 1
            verify(directory)
            assert read_csv(directory / "summary.csv")[0] == entry["summary"]
        fingerprints = {read_csv(ROOT / entry["result"] / "environment.csv")[0]["starting_population_fingerprint"] for entry in threads.values()}
        assert len(fingerprints) == 1
        print("PASS 16 unique parameter configurations, 16 distinct seeds, one independent run each")
        print("PASS 5 separate thread benchmarks with identical initial population fingerprints")
        print("PASS 22 full runs; n=1000, population=4096, generations=10000; complete CSV/checkpoint intervals")
    entries = sorted(suite.values(), key=lambda item: int(item["summary"]["experiment"]))
    histories = {int(entry["summary"]["experiment"]): read_csv(ROOT / entry["result"] / "metrics.csv") for entry in entries}
    expected = [(100,64,.05,1,1),(25,64,.05,1,1),(50,64,.05,1,1),(200,64,.05,1,1),(500,64,.05,1,1),(100,26,.05,1,1),(100,128,.05,1,1),(100,64,.01,1,1),(100,64,.1,1,1),(100,64,.2,1,1),(100,64,.05,.1,1),(100,64,.05,5,1),(100,64,.05,10,1),(100,64,.05,1,.5),(100,64,.05,1,.75),(50,128,.05,5,1)]
    parameter_table = []
    for index, entry in enumerate(entries, 1):
        cfg, summary = configuration(ROOT / entry["result"]), entry["summary"]
        actual = (int(cfg["migration_interval"]), int(summary["migrants_per_island"]), float(cfg["mutation_probability"]), float(cfg["mutation_amplitude"]), float(cfg["crossover_probability"]))
        assert actual == expected[index-1] and cfg["algorithm"] == "modified" and cfg["elite"] == "0" and cfg["threads"] == "128"
        parameter_table.append(dict(configuration=index, name=NAMES[index-1], dt=actual[0], migrants=actual[1], actual_fraction=actual[1]/256, Pm=actual[2], A=actual[3], Pc=actual[4], best_found=summary["best_found"], final_best=summary["final_best"], final_mean=summary["final_mean"], wall_seconds=float(summary["session_wall_ms"])/1000, seed=summary["seed"]))
    write_csv(tables / "configurations.csv", parameter_table)
    classic = next(iter(classic_manifest.values()))
    classic_summary = classic["summary"]
    write_csv(tables / "all_runs.csv", [dict(group="classic" if i == 0 else "modified" if i <= 16 else "threads", result=entry["result"], **entry["summary"]) for i, entry in enumerate(all_entries)])
    thread_table = []
    for entry in sorted(threads.values(), key=lambda item: int(item["summary"]["threads"])):
        summary = entry["summary"]
        row = dict(threads=int(summary["threads"]), wall_seconds=float(summary["session_wall_ms"])/1000)
        for name in ("fitness", "selection", "variation", "migration"):
            row[name + "_gpu_seconds"] = float(summary[name + "_gpu_ms"])/1000
        row.update(total_gpu_seconds=sum(row[name + "_gpu_seconds"] for name in ("fitness", "selection", "variation", "migration")), best_found=summary["best_found"], seed=summary["seed"])
        thread_table.append(row)
    write_csv(tables / "threads.csv", thread_table)
    for field, name in (("best", "comparison_best"), ("mean", "comparison_mean"), ("best_found", "comparison_best_found")):
        series = [(f"{i:02d} {NAMES[i-1]}", [(int(row["generation"]), float(row[field])) for row in histories[i]]) for i in range(1,17)]
        chart(plots / f"{name}.svg", series, name.replace("_", " ").title())
    groups = {"migration_interval": [1,2,3,4,5], "migration_fraction": [1,6,7], "mutation_probability": [1,8,9,10], "mutation_amplitude": [1,11,12,13], "crossover_probability": [1,14,15]}
    for name, indices in groups.items():
        chart(plots / f"{name}.svg", [(f"{i:02d} {NAMES[i-1]}", [(int(row["generation"]), float(row["best_found"])) for row in histories[i]]) for i in indices], name.replace("_", " ").title(), "Best found f(x)")
    chart(plots / "threads_time.svg", [(label, [(row["threads"], row[column]) for row in thread_table]) for label, column in (("Full wall time", "wall_seconds"), ("Sum of GPU operations", "total_gpu_seconds"))], "Execution time T(p)", "Time, seconds", "CUDA threads per block p", False)
    chart(plots / "threads_operations.svg", [(name, [(row["threads"], row[name + "_gpu_seconds"]) for row in thread_table]) for name in ("fitness", "selection", "variation", "migration")], "GPU operation timing", "Time, seconds", "CUDA threads per block p", False)
    classic_history = read_csv(ROOT / classic["result"] / "metrics.csv")
    chart(plots / "classic_vs_modified.svg", [("Classic", [(int(row["generation"]), float(row["best_found"])) for row in classic_history]), ("Modified base", [(int(row["generation"]), float(row["best_found"])) for row in histories[1]])], "Classic vs modified base", "Best found f(x)")
    best = min(parameter_table, key=lambda row: float(row["best_found"]))
    fastest = min(thread_table, key=lambda row: row["wall_seconds"])
    check_logs = sorted((ROOT / "results/environment").glob("verification_*/tests.log"))
    raw = check_logs[-1].read_bytes()
    tests = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8", errors="replace")
    assert "100% tests passed, 0 tests failed out of 3" in tests
    assertion_counts = re.findall(r"(\d+) assertions", tests)
    environment = read_csv(ROOT / classic["result"] / "environment.csv")[0]
    sanitizer = []
    for name in ("modified_memcheck_final.log", "modified_synccheck_final.log"):
        text = (ROOT / "results/environment" / name).read_text(encoding="utf-8", errors="replace")
        assert "ERROR SUMMARY: 0 errors" in text
        sanitizer.append(name)
    lines = ["# Отчёт: островной генетический алгоритм на CUDA", "", "## 1. Объём выполненной работы", "", "Выполнены 22 полноразмерных запуска: классический — 1, параметрические эксперименты модифицированной версии — ровно 16 (по одному независимому seed), отдельное сравнение p — 5. Во всех: 1000 вещественных генов, 16 островов по 256 особей, диапазон [-100,100], 10000 поколений. Тестовые benchmark и проверки восстановления не включены в эти 22 запуска.", "", f"GPU: **{environment['gpu']}**, compute capability {environment['compute_major']}.{environment['compute_minor']}; CUDA Runtime {environment['runtime']}, Driver API {environment['driver_api']}. Нативная Windows, CUDA C++17/MSVC, без WSL и без симуляции GPU.", "", "## 2. Реализация и согласованные правила", "", "Классика: турнир из двух разных кандидатов с победой лучшего, двухточечное скрещивание Pc=0,9, мутация Pm=0,01 с добавкой U(-1,1), одна элитная особь на остров. Эти не заданные вариантом настройки сохранены от проверенной первой версии, а не выдаются за требования задания. Мигранты выбираются случайно, без повторений.", "", "Модификация: случайное разбиение всей популяции острова на пары без повторений; победа лучшего с вероятностью 0,8; сохранение 128 победителей; случайные 64 пары победителей создают 128 потомков. Для каждого гена каждого потомка используется независимый коэффициент U(0,1). Мутация касается только потомков, после неё координаты ограничиваются. Дополнительного элитизма в популяции нет.", "", "При несрабатывании Pc каждый из двух потомков копирует одного случайно выбранного родителя целиком; затем применяется обычная мутация. Выбор родителя независим между потомками. Центральная миграция переносит половину лучших и половину случайных из остальных, без повторений и без возврата на исходный остров. Для №6 согласовано округление 25,6 до 26 особей: 13 лучших + 13 случайных; фактическая доля **10,15625%**.", "", "Внешний архив сохраняет лучшее решение каждого поколения исключительно для отчёта/checkpoint и не участвует в отборе. Поэтому `best_found` может быть меньше `final_best`: это ожидаемая потеря прежнего лучшего в неэлитистской модифицированной популяции, а не ошибка.", "", "## 3. Проверка корректности", "", f"CTest: **3/3 успешно**, числа проверок отдельных наборов: {', '.join(assertion_counts)}. Проверены известные значения Растригина, все p, вероятности Pc=0/0,5/0,75/1 и Pm=0/1, отбор 80/20, уникальность турниров, неизменность выживших, отсутствие дополнительного элитизма, происхождение и состав мигрантов, размер популяции, диапазоны, сравнение с CPU, checkpoint и точное продолжение RNG/архива.", "", "Compute Sanitizer: memcheck и synccheck — **0 ошибок** на GPU-тестах модифицированной версии. На полном масштабе GPU проверяет координаты и конечность фитнеса при каждом вычислении функции; CPU сверяет всю популяцию в начале, каждые 1000 поколений и в конце. Каждый план миграции проверяется по индексам, количеству, уникальности и происхождению. Полная побитовая проверка переноса всех генов включена в тестах/diagnostics=1, но отключена в полноразмерных измерениях.", "", "Независимый Python-аудит проверил итоговые координаты, пересчёт функции, метрики островов, интервалы CSV/checkpoint и SVG для всех 22 запусков. Подробности: `audit.log`.", "", "## 4. Классическая версия", "", f"Начальное лучшее: **{float(classic_summary['initial_best']):.6f}**; итоговое лучшее: **{float(classic_summary['best_found']):.6f}**; итоговое среднее: **{float(classic_summary['final_mean']):.6f}**. Полное время сессии: **{float(classic_summary['session_wall_ms'])/1000:.3f} с**.", "", "![Классика и базовая модификация](plots/classic_vs_modified.svg)", "", "## 5. Результаты 16 конфигураций", "", "`Лучшее найденное` — минимум за все поколения; `лучшее финальное` и среднее относятся к популяции поколения 10000. Время включает инициализацию, проверки, передачу метрик, checkpoint и сохранение результатов.", "", "| № | Конфигурация | Лучшее найденное | Лучшее финальное | Среднее финальное | Время, с | Seed |", "|---:|---|---:|---:|---:|---:|---:|"]
    for row in parameter_table:
        lines.append(f"| {row['configuration']} | {row['name']} | {float(row['best_found']):.6f} | {float(row['final_best']):.6f} | {float(row['final_mean']):.6f} | {row['wall_seconds']:.3f} | {row['seed']} |")
    lines.extend(["", f"Наименьшее найденное значение в выполненной серии: **№{best['configuration']} ({best['name']}), f={float(best['best_found']):.6f}**. Глобальный минимум 0 не достигнут. Результат показывает работоспособность и улучшение решений, но не доказывает глобальную оптимальность.", "", "![Лучшее](plots/comparison_best.svg)", "", "![Среднее](plots/comparison_mean.svg)", "", "### Влияние отдельных параметров", "", "В каждой группе присутствует базовая конфигурация №1; остальные изменяют соответствующий параметр. Seed различаются согласно ТЗ, поэтому различия включают влияние случайной реализации, а не только параметра."])
    for name in groups:
        lines.extend(["", f"![{name}](plots/{name}.svg)"])
    lines.extend(["", "## 6. Влияние размера CUDA-блока", "", "Эти пять запусков отделены от параметрической серии. Использована одна базовая модифицированная конфигурация, одинаковый seed и одинаковый отпечаток начальной популяции. p — реальное число потоков на блок, а не число островов. Возможные расхождения дальнейших траекторий из-за порядка суммирования double не смешиваются с изменением исходных данных.", "", "| p | Полное время, с | Фитнес GPU, с | Отбор GPU, с | Вариация GPU, с | Миграция GPU, с |", "|---:|---:|---:|---:|---:|---:|"])
    for row in thread_table:
        lines.append(f"| {row['threads']} | {row['wall_seconds']:.3f} | {row['fitness_gpu_seconds']:.3f} | {row['selection_gpu_seconds']:.3f} | {row['variation_gpu_seconds']:.3f} | {row['migration_gpu_seconds']:.3f} |")
    lines.extend(["", f"Минимальное полное время в этой одиночной серии получено при **p={fastest['threads']}**. Это измерение на данном ноутбуке, не универсально оптимальный размер блока. Варьирование частот/температуры, фоновые процессы и отсутствие повторов ограничивают точность сравнения.", "", "![T(p)](plots/threads_time.svg)", "", "![Операции GPU](plots/threads_operations.svg)", "", "## 7. Архитектура и учёт времени", "", "Основная функция: один CUDA-блок на особь, сумма через CUB BlockReduce. Архив также использует BlockReduce, лучшие мигранты выбираются после CUB BlockRadixSort. Отбор, вариация, сбор/перенос мигрантов и RNG выполняются на GPU; общая популяция остаётся в GPU-памяти. Построение маленькой центральной перестановки использует один поток GPU; ограниченное перемешивание не заявляется равномерным по всем допустимым перестановкам.", "", "Проверена альтернатива `fitness_layout=1`: один поток на особь с последовательным обходом генов. Benchmark 300 поколений сохранён в `results/benchmarks/preflight/benchmark.csv`. Сравнение CUDA Events показало меньшую стоимость фитнеса у блочной редукции; различие общего wall time на коротком запуске не интерпретируется как устойчивое преимущество. Основные эксперименты выполнялись с `fitness_layout=0`.", "", "CUDA Events измеряют группы операций с синхронизацией. `fitness_gpu_ms` включает обновление внешнего архива; `variation_gpu_ms` — совместное скрещивание и мутацию; `migration_gpu_ms` — сортировку/планирование/перенос, но не последующее вычисление функции (оно в fitness). CPU-проверки индексов и ввод-вывод входят только в wall time. Это проверяемая инструментированная реализация, а не измерение предельной пропускной способности GPU.", "", "## 8. Сохранение и восстановление", "", "Метрики и координаты лучшего найденного решения сбрасываются в файлы каждые 100 поколений, checkpoint — каждые 1000 и в конце. Версия checkpoint 2 хранит популяцию, параметры, seed/поколение, состояния RNG для дискретных операций и внешний архив. Геновые Philox-последовательности восстанавливаются из seed/индекса/счётчика поколения; их диапазон подпоследовательностей отделён от состояний турниров/миграции. Контрольная сумма обнаруживает случайное повреждение; запись выполняется через временный файл и переименование без перезаписи завершённых checkpoint.", "", "При аварии возможна потеря вычислительного прогресса после последнего checkpoint; уже сброшенные CSV и сохранённые решения остаются доступными. Абсолютная защита от отказа диска/питания не заявляется. При продолжении GPU-счётчики кумулятивны, wall time относится только к новой сессии.", "", "## 9. Ограничения выводов", "", "- Ровно один независимый запуск каждой конфигурации: нет доверительных интервалов, оценок дисперсии и доказательства статистического превосходства.", "- Начальные случайные состояния разных конфигураций различаются; причинный эффект параметра без повторов изолировать нельзя.", "- Снижение Растригина и прохождение тестов не доказывают достижение глобального минимума.", "- Сравнение p выполнено отдельно с одинаковым seed; время включает проверки и сохранение данных.", "", "## 10. Файлы и воспроизводимость", "", "- `tables/configurations.csv` — итоговая таблица 16 конфигураций и все изменяемые параметры.", "- `tables/threads.csv` — T(p) и отдельные времена операций.", "- `tables/all_runs.csv` — сводка всех 22 запусков с путями к исходным данным.", "- `plots/` — сводные SVG; в каталоге каждого запуска есть собственные CSV, решения, checkpoint и графики.", "- `audit.log` — независимая проверка файлов.", "- `../../benchmarks/preflight/` — предварительные измерения; команды воспроизведения — в README проекта."])
    base_value = float(parameter_table[0]["best_found"])
    def change(number):
        return 100 * (float(parameter_table[number - 1]["best_found"]) / base_value - 1)
    conclusions = [
        "### Анализ полученных результатов",
        "",
        f"Базовая модификация получила {base_value:.2f}, классика — {float(classic_summary['best_found']):.2f}: базовая модификация в этом опыте не улучшила классическую. Лучшая модификация №{best['configuration']} снизила значение относительно классики на {100*(1-float(best['best_found'])/float(classic_summary['best_found'])):.2f}%.",
        "",
        f"- Миграция: dt=25 и dt=50 дали значения ниже базового соответственно на {-change(2):.2f}% и {-change(3):.2f}%; редкая миграция dt=200/500 не дала улучшения в этих запусках.",
        f"- Доля миграции: 26/256 дала изменение {change(6):+.2f}% к базовому значению; 50% — {change(7):+.2f}% (отрицательное изменение лучше).",
        f"- Вероятность мутации: Pm=1% дала {float(parameter_table[7]['best_found']):.2f}, на {-change(8):.2f}% ниже базы; Pm=20% — {float(parameter_table[9]['best_found']):.2f}, на {change(10):.2f}% выше базы.",
        f"- Амплитуда мутации: A=0,1 дала лучший результат серии, на {-change(11):.2f}% ниже базы; A=5 и A=10 в этих запусках ухудшили результат соответственно на {change(12):.2f}% и {change(13):.2f}%.",
        f"- Скрещивание: Pc=50% дало изменение {change(14):+.2f}%, Pc=75% — {change(15):+.2f}% относительно Pc=100%. Комбинированная конфигурация №16 не стала лучшей ({float(parameter_table[15]['best_found']):.2f}).",
        "",
        "Эти наблюдения согласуются с пользой более мягкой мутации для уточнения решения в данной серии, но не доказывают причинное или статистически устойчивое преимущество: для каждого набора использован только один, причём разный seed.",
        "",
    ]
    insertion = lines.index("## 6. Влияние размера CUDA-блока")
    lines[insertion:insertion] = conclusions
    resume_checks = read_csv(ROOT / "results/verification/resumes/checks.csv")
    assert len(resume_checks) == 3 and all(row["exact_match"] == "1" for row in resume_checks)
    insertion = lines.index("## 9. Ограничения выводов")
    lines[insertion:insertion] = [
        "Полноразмерные классический и базовый модифицированный запуски восстановлены с поколения 9000 и продолжены до 10000. Все пересекающиеся глобальные и поостровные метрики функции, итоговые координаты и внешний архив совпали точно. Также проверено точное продолжение старого checkpoint версии 1 с поколения 100 до 200. Таблица проверки: `../../verification/resumes/checks.csv`. Эти продолжения являются проверками тех же траекторий, а не новыми независимыми повторами конфигураций.",
        "",
    ]
    benchmark_rows = read_csv(ROOT / "results/benchmarks/preflight/benchmark.csv")
    write_csv(tables / "benchmark.csv", benchmark_rows)
    block = next(row for row in benchmark_rows if row["run"] == "modified_300")
    serial = next(row for row in benchmark_rows if row["run"] == "modified_serial_300")
    insertion = lines.index("## 8. Сохранение и восстановление")
    lines[insertion:insertion] = [
        f"Benchmark 300 поколений: блочная редукция — {float(block['fitness_gpu_ms']):.3f} мс GPU на фитнес, один поток на особь — {float(serial['fitness_gpu_ms']):.3f} мс. Полное время процессов соответственно {float(block['wall_ms']):.3f} и {float(serial['wall_ms']):.3f} мс; противоположный порядок wall time показывает существенное влияние накладных расходов короткого опыта. Исходные измерения и грубые линейные прогнозы сохранены в `tables/benchmark.csv`; прогноз не подменяет фактическое время полных запусков.",
        "",
    ]
    lines.extend([
        "",
        f"Журнал последнего CTest: `{check_logs[-1].relative_to(ROOT).as_posix()}`. Журналы Compute Sanitizer: `results/environment/{sanitizer[0]}` и `results/environment/{sanitizer[1]}`.",
    ])
    audit.write("PASS all 16 parameter tuples match the agreed experiment table, including 26 migrants for configuration 06\n")
    audit.write("PASS exact full-size classic/modified checkpoint continuation and legacy v1 compatibility\n")
    audit.write("PASS CTest 3/3; final modified memcheck and synccheck report zero errors\n")
    (output / "audit.log").write_text(audit.getvalue(), encoding="utf-8")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    html_parts = ['<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Отчёт CUDA GA</title><style>html{background:white;color-scheme:light}body{background:white;font:16px/1.55 sans-serif;max-width:1320px;margin:32px auto;padding:0 20px;color:#222;overflow-wrap:anywhere}h1{font-size:clamp(1.5rem,3vw,2.2rem)}table{display:block;overflow-x:auto;border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccc;padding:6px;text-align:right}td:nth-child(2),th:nth-child(2){text-align:left}img{width:100%;height:auto}code{background:#eee}pre{white-space:pre-wrap}</style><body>']
    in_table = False
    for line in lines:
        if line.startswith("|---"):
            continue
        if line.startswith("|"):
            if not in_table: html_parts.append("<table>"); in_table = True
            html_parts.append("<tr>" + "".join(f"<td>{html.escape(cell.strip())}</td>" for cell in line.strip("|").split("|")) + "</tr>")
            continue
        if in_table: html_parts.append("</table>"); in_table = False
        if line.startswith("!["):
            alt, source = line[2:].split("](", 1)
            html_parts.append(f'<img src="{html.escape(source[:-1])}" alt="{html.escape(alt)}">')
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            html_parts.append(f"<h{level}>{html.escape(line[level:].strip())}</h{level}>")
        elif line:
            text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(line))
            text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
            html_parts.append(f"<p>{text}</p>")
    if in_table: html_parts.append("</table>")
    html_parts.append("</body></html>")
    (output / "REPORT.html").write_text("\n".join(html_parts), encoding="utf-8")
    print(audit.getvalue(), end="")
    print(f"REPORT={output.relative_to(ROOT).as_posix()}/REPORT.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/experiments/report")
    report(parser.parse_args().output.resolve())
